"""Reproducible PPO navigation experiment. Requires numpy, torch, matplotlib."""
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N=7
OBSTACLES={(1,1),(1,2),(2,4),(3,2),(3,4),(4,2),(5,4)}
ACTIONS=[(-1,0),(1,0),(0,-1),(0,1)]
class RobotWorld:
    def __init__(self,seed=42): self.rng=random.Random(seed); self.reset()
    def reset(self):
        cells=[(r,c) for r in range(N) for c in range(N) if (r,c) not in OBSTACLES]
        self.pos,self.goal=self.rng.sample(cells,2);self.steps=0;return self.obs()
    def obs(self):
        p=self.pos;g=self.goal
        return np.array([p[0]/6,p[1]/6,g[0]/6,g[1]/6,(g[0]-p[0])/6,(g[1]-p[1])/6]+[float(not(0<=p[0]+dr<N and 0<=p[1]+dc<N) or (p[0]+dr,p[1]+dc) in OBSTACLES) for dr,dc in ACTIONS],dtype=np.float32)
    def step(self,action):
        dr,dc=ACTIONS[action];nr,nc=self.pos[0]+dr,self.pos[1]+dc;self.steps+=1
        collision=not(0<=nr<N and 0<=nc<N) or (nr,nc) in OBSTACLES
        before=abs(self.pos[0]-self.goal[0])+abs(self.pos[1]-self.goal[1])
        if not collision:self.pos=(nr,nc)
        after=abs(self.pos[0]-self.goal[0])+abs(self.pos[1]-self.goal[1])
        success=self.pos==self.goal;timeout=self.steps>=35
        reward=-0.04+0.12*(before-after)-0.2*collision+3.0*success
        return self.obs(),reward,success or timeout,{'success':success,'collision':collision,'timeout':timeout}

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__();self.base=nn.Sequential(nn.Linear(10,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh());self.pi=nn.Linear(64,4);self.v=nn.Linear(64,1)
    def forward(self,x): h=self.base(x);return self.pi(h),self.v(h).squeeze(-1)

def evaluate(model,seed=1000,episodes=200,random_policy=False,record=False):
    env=RobotWorld(seed);out=[];paths=[]
    for ep in range(episodes):
        obs=env.reset();start=env.pos;goal=env.goal;path=[start];ret=0;coll=0
        for t in range(35):
            if random_policy:a=env.rng.randrange(4)
            else:
                with torch.no_grad(): a=int(model(torch.tensor(obs).unsqueeze(0))[0].argmax(-1).item())
            obs,r,done,info=env.step(a);ret+=r;coll+=int(info['collision']);path.append(env.pos)
            if done:break
        out.append({'episode':ep,'success':int(info['success']),'steps':t+1,'collisions':coll,'return':round(ret,4)})
        if record and ep<5:paths.append({'start':start,'goal':goal,'path':path,'success':info['success']})
    return out,paths

def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    env=RobotWorld(args.seed);model=ActorCritic();opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    obs=env.reset();history=[];total=0;episode_returns=[];epret=0
    while total<args.steps:
        S=[];A=[];LP=[];R=[];D=[];V=[]
        horizon=min(1024,args.steps-total)
        for _ in range(horizon):
            x=torch.tensor(obs).unsqueeze(0)
            with torch.no_grad(): logits,value=model(x);dist=Categorical(logits=logits);action=dist.sample();logp=dist.log_prob(action)
            nxt,reward,done,info=env.step(int(action.item()))
            S.append(obs);A.append(int(action.item()));LP.append(float(logp.item()));R.append(reward);D.append(float(done));V.append(float(value.item()))
            epret+=reward;obs=env.reset() if done else nxt
            if done:episode_returns.append(epret);epret=0
        with torch.no_grad():next_v=float(model(torch.tensor(obs).unsqueeze(0))[1].item())
        adv=np.zeros(horizon,dtype=np.float32);gae=0
        for t in reversed(range(horizon)):
            nextval=next_v if t==horizon-1 else V[t+1]
            delta=R[t]+0.99*nextval*(1-D[t])-V[t]
            gae=delta+0.99*0.95*(1-D[t])*gae;adv[t]=gae
        returns=adv+np.array(V,dtype=np.float32)
        s=torch.tensor(np.array(S));a=torch.tensor(A);old=torch.tensor(LP);adv=torch.tensor(adv);rets=torch.tensor(returns)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        for epoch in range(5):
            for idx in torch.randperm(horizon).split(256):
                logits,values=model(s[idx]);dist=Categorical(logits=logits);ratio=torch.exp(dist.log_prob(a[idx])-old[idx]);sur1=ratio*adv[idx];sur2=torch.clamp(ratio,0.8,1.2)*adv[idx]
                loss=-torch.minimum(sur1,sur2).mean()+0.5*((values-rets[idx])**2).mean()-0.01*dist.entropy().mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),0.5);opt.step()
        total+=horizon
        if total%5120<1024 or total==args.steps:
            results,_=evaluate(model,seed=8000,episodes=100)
            rate=np.mean([x['success'] for x in results]);history.append({'steps':total,'success_rate':round(float(rate),3),'recent_train_return':round(float(np.mean(episode_returns[-100:])),3) if episode_returns else None})
            print(f'steps={total} success={rate:.3f}',flush=True)
    torch.save(model.state_dict(),out/'ppo_model.pt')
    baseline,_=evaluate(model,seed=2026,episodes=300,random_policy=True)
    trained,paths=evaluate(model,seed=2026,episodes=300,record=True)
    def savecsv(name,rows):
        with open(out/name,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    savecsv('training_curve.csv',history);savecsv('ppo_evaluation.csv',trained);savecsv('random_baseline.csv',baseline)
    def summary(rows):return {'success_rate':float(np.mean([r['success'] for r in rows])),'mean_steps':float(np.mean([r['steps'] for r in rows])),'mean_collisions':float(np.mean([r['collisions'] for r in rows])),'mean_return':float(np.mean([r['return'] for r in rows]))}
    summary_data={'seed':args.seed,'train_steps':args.steps,'evaluation_episodes':300,'ppo':summary(trained),'random':summary(baseline),'environment':{'grid':'7x7','obstacles':sorted([list(x) for x in OBSTACLES]),'max_episode_steps':35,'observation_dim':10,'action_count':4},'note':'One training seed and one held-out evaluation seed; exploratory demonstration, not statistical proof.'}
    (out/'results.json').write_text(json.dumps(summary_data,indent=2));(out/'sample_paths.json').write_text(json.dumps(paths,indent=2))
    fig,ax=plt.subplots(figsize=(8,4));ax.plot([h['steps'] for h in history],[h['success_rate'] for h in history],marker='o');ax.set(xlabel='Environment training steps',ylabel='Greedy evaluation success rate',title='PPO navigation learning curve',ylim=(0,1));ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4));ax.bar(['Random','PPO'],[summary_data['random']['success_rate'],summary_data['ppo']['success_rate']]);ax.set(ylabel='Success rate (300 episodes)',title='Held-out evaluation',ylim=(0,1));fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    print(json.dumps(summary_data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=50000);p.add_argument('--seed',type=int,default=42);p.add_argument('--out',default='results');train(p.parse_args())
