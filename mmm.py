import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
import pymc as pm
import pytensor.tensor as pt
import arviz as az

def main():
    out = Path("figures")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    T, L = 156, 8
    names = ["Google", "Facebook", "YouTube"]
    t = np.arange(T)
    X = rng.uniform(.2, 5, (T, 3))
    XL = np.stack([np.pad(X, ((l,0),(0,0)))[:T] for l in range(L)], axis=1)
    theta0, k0, b0 = np.array([.2,.5,.75]), np.array([1.,2.,3.]), np.array([8.,10.,12.])
    w = theta0**np.arange(L)[:,None]
    w /= w.sum(axis=0)
    A = (XL*w).sum(axis=1)
    y = rng.normal(20+4*t/T+2*np.sin(2*np.pi*t/52)+(b0*A/(A+k0)).sum(axis=1), .8)
    n = T-26

    def save(name):
        plt.tight_layout()
        plt.savefig(out / name, dpi=160)
        plt.close()

    plt.figure()
    plt.plot(np.arange(L), w, marker="o")
    plt.legend(names)
    plt.xlabel("Lag (weeks)")
    plt.ylabel("Normalized adstock weight")
    save("adstock.png")
    plt.figure()
    grid = np.linspace(0,5,100)
    plt.plot(grid, b0*grid[:,None]/(grid[:,None]+k0))
    plt.legend(names)
    plt.xlabel("Weekly spend ($1000)")
    plt.ylabel("Synthetic incremental revenue ($1000)")
    save("saturation.png")
    with pm.Model(coords={"channel":names,"week":t}) as model:
        alpha = pm.Normal("alpha",20,10)
        gamma = pm.Normal("gamma",0,5)
        d1 = pm.Normal("d1",0,5)
        d2 = pm.Normal("d2",0,5)
        theta = pm.Beta("theta",2,2,dims="channel")
        K = pm.LogNormal("K",np.log(2),.8,dims="channel")
        beta = pm.HalfNormal("beta",15,dims="channel")
        sigma = pm.HalfNormal("sigma",3)
        weights = theta[None,:]**np.arange(L)[:,None]
        weights /= pt.sum(weights,axis=0)
        a = pt.sum(pt.as_tensor_variable(XL)*weights,axis=1)
        c = pm.Deterministic("contribution",beta*a/(a+K),dims=("week","channel"))
        mu = pm.Deterministic("mu",alpha+gamma*t/T+d1*np.sin(2*np.pi*t/52)+d2*np.cos(2*np.pi*t/52)+c.sum(axis=1),dims="week")
        pm.Normal("revenue",mu[:n],sigma,observed=y[:n])
        prior = pm.sample_prior_predictive(samples=300,random_seed=42)
        idata = pm.sample(1000,tune=1000,chains=4,cores=2,target_accept=.95,random_seed=42)
    summary = az.summary(idata,var_names=["theta","K","beta","sigma","alpha","gamma","d1","d2"])
    summary.to_csv("diagnostics.csv")
    p = idata.posterior.stack(sample=("chain","draw"))
    m = p.mu.transpose("sample","week").values
    pred = rng.normal(m,p.sigma.values[:,None])
    lo,hi = np.quantile(pred,[.05,.95],axis=0)
    plt.figure(figsize=(10,4))
    plt.plot(t,y,color="black",alpha=.6,label="Observed")
    plt.plot(t,m.mean(axis=0),label="Posterior mean")
    plt.fill_between(t,lo,hi,alpha=.2,label="90% predictive interval")
    plt.axvline(n-.5,linestyle="--",color="gray",label="Holdout begins")
    plt.legend()
    plt.xlabel("Week")
    plt.ylabel("Revenue ($1000)")
    save("prediction.png")
    b = p.beta.transpose("sample","channel").values
    k = p.K.transpose("sample","channel").values
    plt.figure()
    for j,name in enumerate(names):
        curves = b[:,j,None]*grid/(grid+k[:,j,None])
        lo,med,hi = np.quantile(curves,[.05,.5,.95],axis=0)
        plt.plot(grid,med,label=name)
        plt.fill_between(grid,lo,hi,alpha=.15)
    plt.legend()
    plt.xlabel("Weekly spend ($1000)")
    plt.ylabel("Incremental revenue ($1000)")
    save("response.png")
    def incremental(x):
        return (b*x/(x+k)).sum(axis=1)
    equal = np.full(3,2.)
    opt = minimize(lambda x:-incremental(x).mean(),equal,
                   bounds=list(zip(X[:n].min(axis=0),X[:n].max(axis=0))),
                   constraints=[{"type":"eq","fun":lambda x:x.sum()-6}],
                   method="SLSQP")
    if not opt.success:
        raise RuntimeError(opt.message)
    plt.figure()
    ix = np.arange(3)
    plt.bar(ix-.18,equal,.36,label="Equal")
    plt.bar(ix+.18,opt.x,.36,label="Optimized")
    plt.xticks(ix,names)
    plt.ylabel("Weekly spend ($1000)")
    plt.legend()
    save("allocation.png")
    c = p.contribution.transpose("sample","week","channel").values
    roas = c[:,L-1:n].sum(axis=1)/X[L-1:n].sum(axis=0)
    baseline = np.column_stack([np.ones(T),t/T,np.sin(2*np.pi*t/52),np.cos(2*np.pi*t/52)])
    base_pred = baseline@np.linalg.lstsq(baseline[:n],y[:n],rcond=None)[0]
    report = f"""# Run results

Synthetic data only; all monetary values are in thousands of dollars.

- Holdout MAE: {np.abs(y[n:]-m.mean(axis=0)[n:]).mean():.3f}
- Baseline holdout MAE: {np.abs(y[n:]-base_pred[n:]).mean():.3f}
- Holdout predictive interval coverage: {np.mean((y[n:]>=np.quantile(pred,.05,axis=0)[n:])&(y[n:]<=np.quantile(pred,.95,axis=0)[n:])):.3f}
- Divergences: {int(idata.sample_stats.diverging.sum())}
- Max R-hat: {summary.r_hat.max():.3f}
- Minimum bulk ESS: {summary.ess_bulk.min():.0f}
- ROAS medians: {np.median(roas,axis=0).round(3).tolist()}
- Optimized allocation: {opt.x.round(3).tolist()}
- Gain (5th, 50th, 95th percentile): {np.quantile(incremental(opt.x)-incremental(equal),[.05,.5,.95]).round(3).tolist()}

Channel order: {names}. Inspect diagnostics before interpreting the results.
"""
    Path("RESULTS.md").write_text(report)
    print(report)

if __name__ == "__main__":
    main()
