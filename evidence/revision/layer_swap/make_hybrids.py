# Swaps whole decoder layers between the D-GLRD model of the paper (default ftol) and the one with the converged allocation (ftol 1e-12). LLaMA-7B, ratio 0.6, seed 42.
import torch,os,json
H=os.path.expanduser('~/GLRD/EXPERIMENTS/'); O=H+'layer_swap/'
P=torch.load(H+'final_results_dr/llama-7b-dr-0.15_hetero/glrd_llama-7b_r0.6_g50_cb8.pt',map_location='cpu')['model_state_dict']
C=torch.load(O+'conv.pt',map_location='cpu')['model_state_dict']
print('same keys',P.keys()==C.keys(),len(P),[k for k in P if '.layers.2.mlp.down' in k],flush=True); assert P.keys()==C.keys()
print('non-layer tensors equal',all(torch.equal(P[k],C[k]) for k in P if '.layers.' not in k))
lay=lambda k:int(k.split('.layers.')[1].split('.')[0]) if '.layers.' in k else -1
n=lambda d:sum(v.numel() for v in d.values()); info={'paper':n(P),'conv':n(C)}
V={'convP2-31':(C,P,{2,31}),'paperC2-31':(P,C,{2,31}),'convP2':(C,P,{2}),'convP10-20':(C,P,{10,20})}
for name,(base,don,L) in V.items():
    d={k:(don[k] if lay(k) in L else base[k]).clone() for k in base}; info[name]=n(d); torch.save({'model_state_dict':d},O+f'{name}_r0.6.pt')
print(json.dumps(info,indent=1)); json.dump(info,open(O+'params.json','w'))
