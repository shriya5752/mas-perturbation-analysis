"""Small independent replays of the two headline comparisons."""
import csv
from pathlib import Path

import numpy as np
import torch

from src.graphs import graphs, matrices
from src.neural import actions, policies
from src.sensitivity import directions, flatten, policy

ROOT = Path("results")
OUT = ROOT / "audit"


def read(stem):
    with (ROOT / stem).open() as f:
        return list(csv.DictReader(f))


def values(rows, metric, **filters):
    matched = [r for r in rows if all(r[k] == str(v) for k,v in filters.items())]
    assert sorted(int(r["seed"]) for r in matched) == list(range(1000,1010))
    return np.array([float(r[metric]) for r in sorted(matched, key=lambda r:r["seed"])])


def check_csv():
    params = read("parameters/runs.csv")
    topo = read("topology/runs.csv")
    assert len(params)==1260 and len(topo)==1230
    assert max(abs(float(r["relative"])-float(r["r"])) for r in params)<1e-14
    for mode in ("raw","corrected"):
        for metric in ("taylor","action_error"):
            slopes = []
            for graph in graphs():
                y = [values(params, metric, graph=graph, controller=mode,
                            role="all",r=r).mean() for r in (.0001,.001,.01)]
                slopes.append(np.log10(y[2]/y[0])/2)
            print(mode, metric, min(slopes), max(slopes))
        y = [values(topo,"error",mode=mode,case="bridge_"+str(w)).mean()
             for w in (.9999,.999,.99)]
        print(mode,"graph slope", np.log10(y[2]/y[0])/2)
    for row in read("neural/runs.csv"):
        stem = row["graph"].lower().replace(" ","_")
        def path(mode):
            return np.loadtxt(ROOT/"neural"/stem/f"{mode}_{row['seed']}.csv",
                              delimiter=",",skiprows=1)
        a = path(row["controller"])
        x = a[:,1:11]
        L = matrices(graphs()[row["graph"]])[2]
        target = np.sqrt(((x-x[0].mean())**2).mean(1))
        obj = sum((x[:,i]-x[:,j])**2/2 for i,j in graphs()[row["graph"]].edges)
        dev = np.sqrt(((x-path("classical")[:,1:11])**2).mean(1))
        drift = abs(x.mean(1)-x[0].mean())
        np.testing.assert_allclose(a[:,11:],np.column_stack(
            [x.std(1),target,drift,obj,dev]),atol=1e-13)
        hits = np.flatnonzero(target<=1e-6)
        assert row["first_hit"] == (str(hits[0]) if hits.size else "")
        residual = np.diff(x,axis=0)+.15*x[:-1]@L
        np.testing.assert_allclose([float(row[k]) for k in ("action_rmse","trajectory_rmse",
            "late_rate","max_drift")], [np.sqrt((residual**2).mean()),np.sqrt((dev**2).mean()),
            (x[-1].mean()-x[-101].mean())/100, drift.max()],atol=1e-13)
    for row in read("summary.csv"):
        stem = row["graph"].lower().replace(" ","_")
        x = np.loadtxt(ROOT/f"{stem}.csv",delimiter=",",skiprows=1)[:,5:]
        L = matrices(graphs()[row["graph"]])[2]
        np.testing.assert_allclose(x[1:],x[:-1]-.15*x[:-1]@L,atol=1e-14)
        assert np.flatnonzero(np.sqrt(((x-x[0].mean())**2).mean(1))<=1e-6)[0]==int(row["first_step_le_1e-6"])
    print("Phase 1 and 2 trajectory checks passed")
    return params,topo


@torch.no_grad()
def replay(seed, params, topo):
    models = policies()
    folder = ROOT/"neural" if seed==17 else OUT/str(seed)
    models.load_state_dict(torch.load(folder/"policies.pt",weights_only=True))
    x = torch.tensor(np.stack([np.random.default_rng(i).normal(size=10) for i in range(1000,1010)]))
    p = flatten(models)
    q = p+.01*directions(p, range(2000,2010))
    L = torch.tensor(matrices(graphs()["Path"])[2])
    changes = []
    rows = []
    for corrected in (False,True):
        mode = "corrected" if corrected else "raw"
        a = b = x
        summed = torch.zeros(10,dtype=x.dtype)
        residual = 0.
        zero = actions(models,torch.zeros_like(x)) if corrected else 0.
        history = [a-b]
        for _ in range(1000):
            u = actions(models,-a@L)-zero
            v = policy(q,(-b@L)[...,None],corrected).squeeze(-1)
            summed += (v-u).mean(1)
            a,b = a+u,b+v
            history.append(b-a)
            residual = max(residual, ((b-a).mean(1)-summed).abs().max().item())
        diff = torch.stack(history)
        rmse = diff.square().mean((0,2)).sqrt().numpy()
        share = diff.mean(2).square().sum(0)/diff.square().mean(2).sum(0)
        changes.append(rmse)
        if seed==17:
            for key,data in [("trajectory",rmse),("extra_drift",abs(summed.numpy()))]:
                np.testing.assert_allclose(data,values(params,key,graph="Path",role="all",
                    controller=mode,r=.01),atol=1e-11)
        print(seed,mode,rmse.mean(),rmse.std(ddof=1),"mean energy",share.mean().item(),
              "max balance error",residual)
        assert residual < 1e-11
        for i in range(10):
            rows.append([seed,mode,i+1000,rmse[i],summed[i].item(),(b-a)[i].mean().item(),share[i].item()])
    z = x.reshape(10,2,5)
    z = (z-z.mean(2,keepdim=True)+torch.tensor([-1.,1.])[None,:,None]).reshape(10,10)
    graph = graphs()["Two clusters"]
    mats = []
    for edge in [None,(4,5),(0,1)]:
        h = graph.copy()
        if edge:
            h.remove_edge(*edge)
        mats.append(matrices(h)[2])
    lap = torch.tensor(np.stack(mats))
    state = z.repeat(3,1,1)
    energy = torch.zeros((2,10),dtype=x.dtype)
    for _ in range(1000):
        state += actions(models,(-state@lap).reshape(-1,10)).reshape_as(state)
        energy += (state[1:]-state[0]).square().mean(2)
    norm = ((energy/1001).sqrt()/z.std(1,correction=0)).numpy()
    for i,case in enumerate(["bridge_0","redundant"]):
        if seed==17:
            np.testing.assert_allclose(norm[i],values(topo,"normalized",case=case,mode="raw"),atol=1e-11)
        for k in range(10):
            rows.append([seed,case,k+1000,norm[i,k],None,None,None])
    for a,b in [changes,norm]:
        print(seed,a.mean(),b.mean(),"ratio",a.mean()/b.mean(),"median paired",np.median(a/b),
              "wins",sum(a>b))
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    params,topo = check_csv()
    with (OUT/"validation.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["training_seed","case","initial_seed","rmse_path_or_normalized_graph",
                         "summed_mean_action_difference","signed_mean_change_difference","mean_energy_fraction"])
        for seed in (17,18,19):
            writer.writerows(replay(seed,params,topo))
