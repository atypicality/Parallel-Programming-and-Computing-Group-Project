import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":0.25,"figure.dpi":150,"pdf.fonttype":42})
C = {"blue":"#2a6fb0","orange":"#d9822b","green":"#3a9a5b","gray":"#777777"}

# Data from results/nmf_bench_4940135.out (synthetic, 6-GPU node) and nmf_bench_4940159.out (real music, 4-GPU node)
g_s = [1,2,4,6]
comp_s=[0.368735,0.194928,0.095146,0.062624]; comm_s=[0.004426,0.009323,0.024443,0.024614]
wr_s=[0.038662,0.066671,0.062386,0.052314]; tot_s=[0.411826,0.270925,0.181978,0.139556]
g_r=[1,2,4]
comp_r=[0.373442,0.193652,0.094858]; tot_r=[0.424583,0.295572,0.179587]
comm_r=[0.010525,0.016093,0.025064]; wr_r=[0.040603,0.085818,0.059658]
rd_s=[0.509976,0.884277,0.660721,0.614213]; bw_s=[4.211,2.429,3.250,3.496]
rd_r=[0.835424,1.038165,0.823672]; bw_r=[2.571,2.069,2.607]
nvme_bw=3.217

# Weak-scaling measurements from sample.txt.
weak_gpu=[1,2,4,6]
weak_comp_1n=[0.192913,0.193780,0.178334,0.175272]
weak_comm_1n=[0.003603,0.007819,0.028975,0.030499]
weak_write_1n=[0.016224,0.065283,0.105493,0.151855]
weak_total_1n=[0.212743,0.266886,0.312805,0.357629]
weak_nodes=[1,2,4]
weak_comp_mn=[0.202090,0.181912,0.172860]
weak_comm_mn=[0.003593,0.007976,0.039056]
weak_write_mn=[0.014969,0.062562,0.065485]
weak_total_mn=[0.220656,0.252453,0.277404]

# Fig 1: strong-scaling speedup
fig,ax=plt.subplots(figsize=(3.3,2.5))
ax.plot([1,6],[1,6],"--",color=C["gray"],lw=1,label="Ideal")
ax.plot(g_s,[comp_s[0]/x for x in comp_s],"o-",color=C["blue"],label="Compute (synthetic)")
ax.plot(g_r,[comp_r[0]/x for x in comp_r],"s-",color=C["green"],label="Compute (real music)")
ax.plot(g_s,[tot_s[0]/x for x in tot_s],"^-",color=C["orange"],label="Total loop (synthetic)")
ax.plot(g_r,[tot_r[0]/x for x in tot_r],"v-",color=C["orange"],alpha=.55,label="Total loop (real music)")
ax.set_xlabel("Number of GPUs (MPI ranks)"); ax.set_ylabel("Speedup over 1 GPU")
ax.set_xticks([1,2,4,6]); ax.legend(frameon=False,fontsize=6.5,loc="upper left")
fig.tight_layout(); fig.savefig("figs/strong_speedup.pdf"); plt.close(fig)

# Fig 2: stacked time breakdown (synthetic)
fig,ax=plt.subplots(figsize=(3.3,2.5))
x=np.arange(4)
ax.bar(x,comp_s,color=C["blue"],label="Compute")
ax.bar(x,comm_s,bottom=comp_s,color=C["orange"],label="Comm (D2H + Allreduce + H2D)")
ax.bar(x,wr_s,bottom=np.add(comp_s,comm_s),color=C["green"],label="Checkpoint write")
for i in range(4):
    ax.text(i,tot_s[i]+0.008,f"{tot_s[i]:.3f}s",ha="center",fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(g_s); ax.set_xlabel("Number of GPUs (MPI ranks)")
ax.set_ylabel("Loop time (s), 30 iterations"); ax.set_ylim(0,0.5)
ax.legend(frameon=False,fontsize=6.5,loc="upper right"); ax.grid(axis="x",visible=False)
fig.tight_layout(); fig.savefig("figs/breakdown.pdf"); plt.close(fig)

# Fig 3: CPU vs GPU per iteration (log)
fig,ax=plt.subplots(figsize=(3.3,2.3))
labels=["6 CPU\nranks","1 GPU","2 GPUs","4 GPUs","6 GPUs"]
vals=[46.951180/5*1000]+[c/30*1000 for c in comp_s]
cols=[C["gray"]]+[C["blue"]]*4
b=ax.bar(range(5),vals,color=cols); ax.set_yscale("log")
for i,v in enumerate(vals): ax.text(i,v*1.25,f"{v:,.2f}" if v<100 else f"{v:,.0f}",ha="center",fontsize=6.5)
ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.set_ylabel("Compute time per iteration (ms)")
ax.set_ylim(1,6e4); ax.grid(axis="x",visible=False)
fig.tight_layout(); fig.savefig("figs/cpu_vs_gpu.pdf"); plt.close(fig)

# Fig 4: MPI-IO read bandwidth and write time
fig,(a1,a2)=plt.subplots(1,2,figsize=(3.3,2.3))
a1.plot(g_s,bw_s,"o-",color=C["blue"],label="GPFS, synthetic")
a1.plot(g_r,bw_r,"s-",color=C["green"],label="GPFS, real")
a1.plot([6],[nvme_bw],"D",color=C["orange"],label="NVMe, synthetic")
a1.set_xlabel("MPI ranks"); a1.set_ylabel("Read bandwidth (GB/s)"); a1.set_xticks([1,2,4,6]); a1.set_ylim(0,5)
a1.legend(frameon=False,fontsize=5.5,loc="lower right")
a2.plot(g_s,[w*1000 for w in wr_s],"o-",color=C["blue"]); a2.plot(g_r,[w*1000 for w in wr_r] if False else [w*1000 for w in wr_r],"s-",color=C["green"])
a2.plot([6],[62.108],"D",color=C["orange"])
a2.set_xlabel("MPI ranks"); a2.set_ylabel("Write time, 2 checkpoints (ms)"); a2.set_xticks([1,2,4,6]); a2.set_ylim(0,100)
fig.tight_layout(); fig.savefig("figs/io.pdf"); plt.close(fig)

# Fig 5: weak scaling with compute, communication, and checkpoint I/O.
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.8,2.35),sharey=True)
for ax,xvals,comp,comm,write,total,title,xlabel in [
    (a1,weak_gpu,weak_comp_1n,weak_comm_1n,weak_write_1n,weak_total_1n,
     "One node", "GPUs (MPI ranks)"),
    (a2,weak_nodes,weak_comp_mn,weak_comm_mn,weak_write_mn,weak_total_mn,
     "One GPU per node", "Nodes (GPUs)")]:
    x=np.arange(len(xvals))
    ax.bar(x,comp,color=C["blue"],label="Compute")
    ax.bar(x,comm,bottom=comp,color=C["orange"],label="Comm")
    ax.bar(x,write,bottom=np.add(comp,comm),color=C["green"],label="Checkpoint I/O")
    ax.plot(x,total,"ko--",ms=3,lw=.8,label="Total loop")
    ax.set_xticks(x); ax.set_xticklabels(xvals)
    ax.set_xlabel(xlabel); ax.set_title(title)
    ax.grid(axis="x",visible=False)
a1.set_ylabel("Time per 30-iteration run (s)")
a1.legend(frameon=False,fontsize=6.5,loc="upper left",ncol=2)
fig.tight_layout(); fig.savefig("figs/weak_scaling.pdf"); plt.close(fig)
print("ok")
