import json, numpy as np, torch, torch.nn as nn
from pulse import data, tasks, model as M, train as T, common as C
d=data.build(); su=tasks.TaskSuite(d['vocab'],seed=0)
torch.manual_seed(0); m=M.Pulse(su.v.total(),d=48,adapter=True,mem=True)
T.train_steps(m,T.make_opt(m,0.2),C.task_step_fn(su,'F_parite',64,0),1800,0.2)
print('joint F', round(T.score_task(m,su,'F_parite',n=400,seed=4242),3), flush=True)
for p in m.parameters(): p.requires_grad_(False)
idx={int(g):i for i,g in enumerate(su.bit)}
def run(classes, steps, lr, hid=32):
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(48,hid),nn.Tanh(),nn.Linear(hid,classes))
    opt=torch.optim.Adam(net.parameters(),lr=lr); rng=np.random.default_rng(0)
    for i in range(steps):
        X,Y=su.batch('F_parite',64,rng)
        with torch.no_grad(): H=m(torch.as_tensor(X),keep_h=True)[1]['hs']
        if classes==2: y=torch.as_tensor([idx[int(v)] for v in Y[:,-1]])
        else: y=torch.as_tensor(Y[:,-1])
        loss=nn.functional.cross_entropy(net(H[:,-1]),y)
        opt.zero_grad(); loss.backward(); opt.step()
    X,Y=su.batch('F_parite',400,np.random.default_rng(4242))
    with torch.no_grad():
        H=m(torch.as_tensor(X),keep_h=True)[1]['hs']; pr=net(H[:,-1]).argmax(-1)
    yy=[idx[int(v)] for v in Y[:,-1]] if classes==2 else Y[:,-1]
    return round(float((pr==torch.as_tensor(yy)).float().mean()),4)
for classes,steps,lr in [(2,900,0.01),(2,2000,0.03),(su.v.total(),2000,0.03)]:
    print(f'tete {classes} sorties, {steps} pas, lr {lr}:', run(classes,steps,lr), flush=True)
