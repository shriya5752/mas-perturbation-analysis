"""Build the report illustrations and enlarge dense plot labels from saved CSVs."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from experiments import parameter_plots, topology_plots
from src.graphs import graphs

OUT = Path("report/figures")
BLUE, ORANGE = "#17405A", "#C44C12"
plt.rcParams.update({"pdf.fonttype": 42})


def canvas(height):
    fig = plt.figure(figsize=(460/72, height/72))
    ax = fig.add_axes([0,0,1,1], xlim=(0,460), ylim=(0,height))
    ax.axis("off")
    return fig, ax


def diagrams():
    fig, ax = canvas(62)
    def box(x,y,w,title,detail,accent=BLUE):
        ax.add_patch(FancyBboxPatch((x,y),w,27,boxstyle="round,pad=0,rounding_size=3",
                                   facecolor="#f4f8fa",edgecolor=accent,lw=.8))
        ax.text(x+w/2,y+17.8,title,ha="center",va="center",color=accent,size=8.1,weight="bold")
        ax.text(x+w/2,y+7.5,detail,ha="center",va="center",size=7.6)
    box(1,17,91,"Classical rule","Linear teacher")
    box(109,17,94,"Neural policies","Raw and corrected")
    box(224,34,108,"Parameter edits","Weights and biases",ORANGE)
    box(224,1,108,"Graph edits","Edges and nodes",ORANGE)
    box(353,17,106,"Validation","Spectra and tangents")
    for a,b in [((92,30.5),(109,30.5)),((203,30.5),(224,47.5)),((203,30.5),(224,14.5)),
                ((332,47.5),(353,30.5)),((332,14.5),(353,30.5))]:
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",color=BLUE,lw=1))
    fig.savefig(OUT/"method.pdf")
    plt.close(fig)

    fig, ax = canvas(73)
    def circle(cx,r,n,angle=0):
        t = np.arange(n)*2*np.pi/n+angle
        return np.column_stack([cx+r*np.cos(t),43+r*np.sin(t)])
    for cx,(name,g) in zip([37,122,206,290,397],graphs().items()):
        pos = circle(cx,25,10)
        if name=="Path":
            pos = np.column_stack([np.linspace(cx-37,cx+37,10),np.full(10,43)])
        if name=="Star":
            pos = np.vstack([[cx,43],circle(cx,25,9,np.pi/2)])
        if name=="Two clusters":
            name="Two cliques"
            pos = np.vstack([circle(cx-30,20,5,2*np.pi/5),circle(cx+30,20,5,np.pi)])
        for i,j in g.edges:
            bridge = name=="Two cliques" and (i,j)==(4,5)
            ax.plot(*pos[[i,j]].T,color=ORANGE if bridge else "#678694",
                    lw=2.4 if bridge else (.45 if name=="Complete" else .9))
        ax.scatter(*pos.T,s=24,color=BLUE,edgecolors="white",lw=.5,zorder=3)
        if name=="Two cliques":
            for i in (4,5):
                ax.text(pos[i,0],49,str(i),ha="center",size=8,color=ORANGE,weight="bold")
        ax.text(cx,3,name,ha="center",color=BLUE,size=9,weight="bold")
    fig.savefig(OUT/"graphs.pdf")
    plt.close(fig)


def comparison():
    fig, axes = plt.subplots(5,3,figsize=(9,9),layout="constrained",sharex=True)
    for ax,title in zip(axes[0],["RMS disagreement","Target RMS","Absolute mean drift"]):
        ax.set_title(title,size=13)
    for row,name in zip(axes,graphs()):
        row[0].set_ylabel(name,size=13)
        folder = Path("results/neural")/name.lower().replace(" ","_")
        for mode,color in [("classical","#0072B2"),("neural","#D55E00")]:
            data = [np.loadtxt(folder/f"{mode}_{s}.csv",skiprows=1,delimiter=",",
                               usecols=(11,12,13)) for s in range(1000,1010)]
            for ax,y in zip(row,np.mean(data,axis=0).T):
                ax.semilogy(np.maximum(y,1e-16),color=color,label=mode,lw=1.6)
        for ax in row:
            ax.grid(alpha=.18)
            ax.tick_params(labelsize=12)
            ax.set_xticks([0,500,1000])
        row[1].axhline(1e-6,color=".4",ls=":",lw=1)
    axes[0,0].legend(fontsize=11,frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Step",size=13)
    fig.savefig(OUT/"comparison.pdf")
    plt.close(fig)


def save(fig,stem):
    if stem not in ("topology", "removal"):
        for ax in fig.axes:
            ax.tick_params(labelsize=12)
            ax.title.set_fontsize(13)
            ax.xaxis.label.set_size(13)
            ax.yaxis.label.set_size(13)
            if ax.get_legend():
                if stem in ("behavior","sensitivity"):
                    handles, labels = ax.get_legend_handles_labels()
                    ax.get_legend().remove()
                    fig.legend(handles,labels,ncol=5,loc="outside lower center",fontsize=12,frameon=False)
                    fig.set_figheight(6.65)
                else:
                    ax.legend(fontsize=11)
        fig.savefig(OUT/f"{stem}.pdf")
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    diagrams()
    comparison()
    shutil.copyfile("results/baseline.pdf",OUT/"baseline.pdf")
    for module in (parameter_plots,topology_plots):
        with TemporaryDirectory() as tmp:
            shutil.copy(module.OUT/"runs.csv",tmp)
            module.OUT = Path(tmp)
            module.save = save
            module.main()

