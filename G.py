"""
╔══════════════════════════════════════════════════════════════════╗
║         CALCULUS SOLVER — Differentiation & Integration          ║
║         Step-by-step solutions with graph visualization          ║
╚══════════════════════════════════════════════════════════════════╝

Requirements (standard scientific stack):
    pip install sympy matplotlib numpy

Optional (richer terminal UI):
    pip install rich

Usage:
    python calculus_solver.py
"""

import sys, os
import numpy as np
import sympy as sp
from sympy import *
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application,
)

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.rule import Rule
    from rich.prompt import Prompt, Confirm
    from rich import box
    from rich.align import Align
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

x = symbols('x')
TRANS = standard_transformations + (implicit_multiplication_application,)

# ─── ANSI helpers ──────────────────────────────────────────────────────────────
A = {
    "reset":"\033[0m","bold":"\033[1m","dim":"\033[2m",
    "cyan":"\033[36m","magenta":"\033[35m","yellow":"\033[33m",
    "green":"\033[32m","red":"\033[31m","white":"\033[97m",
    "bcyan":"\033[96m","bmagenta":"\033[95m","byellow":"\033[93m",
    "bgreen":"\033[92m","bblue":"\033[94m",
}
def _c(*codes): return "".join(A.get(c,"") for c in codes)
def _w():
    try: return os.get_terminal_size().columns
    except: return 72

# ─── Unified UI layer ──────────────────────────────────────────────────────────
def ui_rule(title="", color="cyan"):
    if HAS_RICH:
        console.print(Rule(f"[bold {color}]{title}[/bold {color}]"))
    else:
        w = _w(); c = _c("bold", color)
        if title:
            pad = max(0,(w-len(title)-4)//2)
            print(f"{c}{'─'*pad}  {title}  {'─'*pad}{A['reset']}")
        else:
            print(f"{c}{'─'*w}{A['reset']}")

def ui_panel(text, border="green"):
    if HAS_RICH:
        console.print(Panel(f"[bold {border}]{text}[/bold {border}]",
                            border_style=border, padding=(0,2)))
    else:
        w=_w(); c=_c("bold",border)
        print(f"{c}╔{'═'*(w-2)}╗\n║  {text}{' '*(w-4-len(text))}║\n╚{'═'*(w-2)}╝{A['reset']}")

def ui_step(label, value):
    if HAS_RICH:
        console.print(f"  [bold cyan]{label}[/bold cyan]")
        for l in str(value).split("\n"): console.print(f"    [white]{l}[/white]")
        console.print()
    else:
        print(f"  {_c('bold','bcyan')}{label}{A['reset']}")
        for l in str(value).split("\n"): print(f"    {l}")
        print()

def ui_table(headers, rows, title="", border_color="cyan"):
    if HAS_RICH:
        t = Table(title=f"[bold yellow]{title}[/bold yellow]" if title else None,
                  box=box.ROUNDED, border_style=border_color, show_lines=True)
        for i,h in enumerate(headers):
            t.add_column(h, style="bold yellow" if i==0 else "white")
        for row in rows: t.add_row(*row)
        console.print(t)
    else:
        cw=[max(len(h),max((len(str(r[i])) for r in rows),default=0)) for i,h in enumerate(headers)]
        sep="+"+"+ ".join("-"*(w+1) for w in cw)+"+"
        def rstr(cells): return "|"+"| ".join(f" {str(c):<{cw[i]}}" for i,c in enumerate(cells))+"|"
        hc=_c("bold","bcyan")
        if title: print(f"\n{_c('bold','bmagenta')}{title}{A['reset']}")
        print(f"{hc}{sep}\n{rstr(headers)}\n{sep}")
        for r in rows: print(rstr(r))
        print(f"{sep}{A['reset']}\n")

def ui_prompt(label, default=""):
    if HAS_RICH:
        val = Prompt.ask(f"  [bold cyan]{label}[/bold cyan]",
                         default=default if default else "").strip()
        return val if val else default
    else:
        p = f"  {_c('bold','bcyan')}{label}{A['reset']}"
        if default: p += f" [{default}]"
        val = input(p+" : ").strip()
        return val if val else default

def ui_confirm(label, default=True):
    if HAS_RICH:
        return Confirm.ask(f"  [bold cyan]{label}[/bold cyan]", default=default)
    else:
        opts="(Y/n)" if default else "(y/N)"
        v=input(f"  {_c('bold','bcyan')}{label}{A['reset']} {opts} : ").strip().lower()
        return default if not v else v in ("y","yes")

def ui_choice(label, choices, default="1"):
    if HAS_RICH:
        return Prompt.ask(f"  [bold cyan]{label}[/bold cyan]",
                          choices=choices, default=default)
    else:
        v=input(f"  {_c('bold','bcyan')}{label}{A['reset']} [{'/'.join(choices)}] : ").strip()
        return v if v in choices else default

# ─── Identity database ─────────────────────────────────────────────────────────
DIFF_IDS = {
    "Constant Rule":    "d/dx [c] = 0",
    "Power Rule":       "d/dx [x^n] = n·x^(n-1)",
    "Sum/Difference":   "d/dx [f ± g] = f' ± g'",
    "Product Rule":     "d/dx [f·g] = f'g + fg'",
    "Quotient Rule":    "d/dx [f/g] = (f'g - fg') / g²",
    "Chain Rule":       "d/dx [f(g(x))] = f'(g(x))·g'(x)",
    "sin":              "d/dx [sin x] = cos x",
    "cos":              "d/dx [cos x] = -sin x",
    "tan":              "d/dx [tan x] = sec² x",
    "exp (e^x)":        "d/dx [e^x] = e^x",
    "exp (a^x)":        "d/dx [a^x] = a^x·ln(a)",
    "Natural Log":      "d/dx [ln x] = 1/x",
    "arcsin":           "d/dx [arcsin x] = 1/√(1-x²)",
    "arccos":           "d/dx [arccos x] = -1/√(1-x²)",
    "arctan":           "d/dx [arctan x] = 1/(1+x²)",
}
INTEG_IDS = {
    "Power Rule":       "∫ x^n dx = x^(n+1)/(n+1) + C  (n ≠ -1)",
    "1/x":              "∫ 1/x dx = ln|x| + C",
    "Const Multiple":   "∫ c·f(x) dx = c·∫f(x) dx",
    "Sum/Difference":   "∫ (f ± g) dx = ∫f dx ± ∫g dx",
    "e^x":              "∫ e^x dx = e^x + C",
    "a^x":              "∫ a^x dx = a^x/ln(a) + C",
    "sin x":            "∫ sin x dx = -cos x + C",
    "cos x":            "∫ cos x dx = sin x + C",
    "tan x":            "∫ tan x dx = ln|sec x| + C",
    "sec² x":           "∫ sec²x dx = tan x + C",
    "1/√(1-x²)":        "∫ 1/√(1-x²) dx = arcsin x + C",
    "1/(1+x²)":         "∫ 1/(1+x²) dx = arctan x + C",
    "By Parts":         "∫ u dv = uv - ∫ v du",
    "Substitution":     "∫ f(g(x))·g'(x) dx = F(g(x)) + C",
    "Fundamental Thm":  "∫[a,b] f(x)dx = F(b) - F(a),  F'(x)=f(x)",
}

# ─── Identity detectors ────────────────────────────────────────────────────────
def detect_diff(expr):
    u=[]
    if expr.is_Number:           u.append("Constant Rule")
    if expr.is_polynomial(x):   u.append("Power Rule")
    if expr.is_Add:              u.append("Sum/Difference")
    if isinstance(expr,sp.sin): u.append("sin")
    if isinstance(expr,sp.cos): u.append("cos")
    if isinstance(expr,sp.tan): u.append("tan")
    if isinstance(expr,sp.exp): u.append("exp (e^x)")
    if isinstance(expr,sp.log): u.append("Natural Log")
    if isinstance(expr,sp.asin):u.append("arcsin")
    if isinstance(expr,sp.acos):u.append("arccos")
    if isinstance(expr,sp.atan):u.append("arctan")
    for a in expr.args:
        if not a.is_Number and a.has(x) and a != x:
            u.append("Chain Rule"); break
    if expr.is_Mul: u.append("Product Rule")
    return list(dict.fromkeys(u))

def detect_integ(expr):
    u=[]
    if expr.is_Add:              u.append("Sum/Difference")
    if expr.is_Mul:              u.append("Const Multiple")
    if expr.is_polynomial(x):   u.append("Power Rule")
    if isinstance(expr,sp.sin): u.append("sin x")
    if isinstance(expr,sp.cos): u.append("cos x")
    if isinstance(expr,sp.tan): u.append("tan x")
    if isinstance(expr,sp.exp): u.append("e^x")
    if isinstance(expr,sp.log): u.append("1/x")
    return list(dict.fromkeys(u))

# ─── Step builders ─────────────────────────────────────────────────────────────
def build_diff_steps(expr, order=1):
    steps=[("Given  f(x)", sp.pretty(expr))]
    goal = f"d^{order}/dx^{order} [ f(x) ]" if order>1 else "d/dx [ f(x) ]"
    steps.append(("Goal", goal))
    if expr.is_Add:
        steps.append(("Sum / Difference Rule","Differentiate each term separately"))
        for i,p in enumerate(expr.args,1):
            try: steps.append((f"  d/dx [ term {i} ]", sp.pretty(sp.simplify(sp.diff(p,x)))))
            except: pass
    if expr.is_Mul and len(expr.args)==2:
        f_,g_=expr.args
        if f_.has(x) and g_.has(x):
            steps.append(("Product Rule  d/dx[f·g]=f'g+fg'",
                          f"f = {sp.pretty(f_)}\ng = {sp.pretty(g_)}"))
            steps.append(("f'", sp.pretty(sp.diff(f_,x))))
            steps.append(("g'", sp.pretty(sp.diff(g_,x))))
    cur=expr
    for i in range(order):
        cur=sp.diff(cur,x)
        suf={1:"st",2:"nd",3:"rd"}.get(i+1,"th")
        steps.append((f"After {i+1}{suf} derivative", sp.pretty(sp.simplify(cur))))
    result=sp.simplify(cur)
    steps.append(("✔  Final Answer", sp.pretty(result)))
    return steps, result

def build_integ_steps(expr, definite=False, a=None, b=None):
    steps=[("Given  f(x)", sp.pretty(expr))]
    if definite:
        steps.append(("Goal", f"∫ from {a} to {b}  f(x) dx"))
        steps.append(("Step 1", "Find antiderivative  F(x) = ∫ f(x) dx"))
    else:
        steps.append(("Goal", "Find  ∫ f(x) dx"))
    if expr.is_Add:
        steps.append(("Sum Rule","Integrate each term separately"))
        for i,p in enumerate(expr.args,1):
            try: steps.append((f"  ∫ [term {i}] dx", sp.pretty(sp.integrate(p,x))))
            except: pass
    F=sp.integrate(expr,x)
    steps.append(("Antiderivative  F(x)", f"{sp.pretty(F)}  +  C"))
    if definite:
        try:
            fa=F.subs(x,a); fb=F.subs(x,b)
            val=sp.simplify(fb-fa)
            steps.append(("Step 2 — Fundamental Theorem","∫[a,b] = F(b) - F(a)"))
            steps.append((f"F({b})", sp.pretty(sp.simplify(fb))))
            steps.append((f"F({a})", sp.pretty(sp.simplify(fa))))
            steps.append(("✔  Definite Value", sp.pretty(val)))
            return steps, F, val
        except Exception as e:
            steps.append(("Error", str(e))); return steps, F, None
    return steps, F, None

# ─── Plotting ──────────────────────────────────────────────────────────────────
DARK={
    "figure.facecolor":"#0d1117","axes.facecolor":"#161b22",
    "axes.edgecolor":"#30363d","axes.labelcolor":"#e6edf3",
    "axes.titlecolor":"#e6edf3","text.color":"#e6edf3",
    "xtick.color":"#8b949e","ytick.color":"#8b949e",
    "grid.color":"#21262d","grid.linestyle":"--",
    "legend.facecolor":"#161b22","legend.edgecolor":"#30363d",
    "font.family":"monospace",
}
def safe_eval(expr_sym, xs):
    try:
        f=sp.lambdify(x,expr_sym,modules=["numpy"])
        ys=f(xs); return np.where(np.isfinite(ys),ys,np.nan)
    except: return np.full_like(xs,np.nan,dtype=float)

def clamp(ys,pct=2):
    fin=ys[np.isfinite(ys)]
    if not len(fin): return ys
    lo,hi=np.percentile(fin,pct),np.percentile(fin,100-pct)
    mg=abs(hi-lo)
    return np.where((ys>=lo-mg)&(ys<=hi+mg),ys,np.nan)

def style_ax(ax):
    ax.grid(True,alpha=0.3); ax.axhline(0,color="#484f58",lw=0.7)
    ax.axvline(0,color="#484f58",lw=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

def plot_diff(expr, result, order):
    plt.rcParams.update(DARK)
    xs=np.linspace(-4,4,900)
    yf=clamp(safe_eval(expr,xs)); yd=clamp(safe_eval(result,xs))
    fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5.5))
    fig.suptitle(f"Differentiation  (order={order})",fontsize=13,color="#c9d1d9",fontweight="bold")
    a1.plot(xs,yf,color="#58a6ff",lw=2.2,label="f(x)")
    a1.fill_between(xs,yf,alpha=0.07,color="#58a6ff")
    a1.set_title(f"f(x) = {sp.pretty(expr)}",fontsize=9,pad=8)
    a1.set_xlabel("x"); a1.set_ylabel("y"); style_ax(a1); a1.legend(fontsize=8)
    a2.plot(xs,yd,color="#3fb950",lw=2.2,label="f'(x)")
    a2.fill_between(xs,yd,alpha=0.07,color="#3fb950")
    a2.set_title(f"f'(x) = {sp.pretty(result)}",fontsize=9,pad=8)
    a2.set_xlabel("x"); a2.set_ylabel("y"); style_ax(a2); a2.legend(fontsize=8)
    plt.tight_layout()
    out="/tmp/calc_diff.png"
    plt.savefig(out,dpi=130,bbox_inches="tight",facecolor=DARK["figure.facecolor"])
    print(f"\n  Graph saved → {out}"); plt.show()

def plot_integ(expr, F, a=None, b=None, val=None):
    plt.rcParams.update(DARK)
    xs=np.linspace(-5,5,1000)
    yf=clamp(safe_eval(expr,xs)); yF=clamp(safe_eval(F,xs))
    nc=3 if a is not None else 2
    fig,axes=plt.subplots(1,nc,figsize=(5*nc,5.5))
    fig.suptitle("Integration",fontsize=13,color="#c9d1d9",fontweight="bold")
    axes[0].plot(xs,yf,color="#58a6ff",lw=2.2); axes[0].fill_between(xs,yf,alpha=0.08,color="#58a6ff")
    axes[0].set_title("f(x)  — integrand",fontsize=9,pad=8); axes[0].set_xlabel("x"); style_ax(axes[0])
    axes[1].plot(xs,yF,color="#f78166",lw=2.2); axes[1].fill_between(xs,yF,alpha=0.08,color="#f78166")
    axes[1].set_title("F(x)  — antiderivative",fontsize=9,pad=8); axes[1].set_xlabel("x"); style_ax(axes[1])
    if nc==3:
        try:
            af,bf=float(a),float(b)
            xs2=np.linspace(af,bf,400); ys2=clamp(safe_eval(expr,xs2))
            lbl=f"Area ≈ {float(val):.5f}" if val is not None else "Area"
            axes[2].plot(xs,yf,color="#58a6ff",lw=2)
            axes[2].fill_between(xs2,ys2,alpha=0.4,color="#3fb950",label=lbl)
            axes[2].axvline(af,color="#ffa657",lw=1.2,ls="--",label=f"x={af}")
            axes[2].axvline(bf,color="#d2a8ff",lw=1.2,ls="--",label=f"x={bf}")
            axes[2].set_title(f"∫[{af},{bf}] f(x) dx",fontsize=9,pad=8)
            axes[2].set_xlabel("x"); style_ax(axes[2]); axes[2].legend(fontsize=8)
        except Exception as e:
            axes[2].text(0.5,0.5,f"Plot error:\n{e}",ha="center",va="center",
                         transform=axes[2].transAxes,color="#e6edf3")
    plt.tight_layout()
    out="/tmp/calc_integ.png"
    plt.savefig(out,dpi=130,bbox_inches="tight",facecolor=DARK["figure.facecolor"])
    print(f"\n  Graph saved → {out}"); plt.show()

# ─── Sections ──────────────────────────────────────────────────────────────────
def print_banner():
    w=_w()
    if HAS_RICH:
        console.print()
        console.print(Panel(Align.center(Text.from_markup(
            "[bold magenta]🔢  CALCULUS SOLVER[/bold magenta]\n"
            "[dim]Differentiation  ·  Integration  ·  Steps  ·  Graphs[/dim]")),
            border_style="bright_cyan",padding=(1,4))); console.print()
    else:
        c=_c("bold","bcyan"); m=_c("bold","bmagenta")
        print(f"\n{c}╔{'═'*(w-2)}╗\n║{m}{'🔢  CALCULUS SOLVER':^{w-2}}{c}║")
        print(f"║{_c('dim')}{'Differentiation · Integration · Steps · Graphs':^{w-2}}{c}║")
        print(f"╚{'═'*(w-2)}╝{A['reset']}\n")

def print_menu():
    ui_rule("── MAIN MENU ──","cyan")
    entries=[("1","Differentiation       (d/dx  or  higher order)"),
             ("2","Indefinite Integration (∫ f(x) dx + C)"),
             ("3","Definite Integration   (∫ from a to b  f(x) dx)"),
             ("4","Show All Identities"),("5","Exit")]
    if HAS_RICH:
        t=Table(show_header=False,box=box.ROUNDED,border_style="cyan",padding=(0,2))
        t.add_column(style="bold yellow",no_wrap=True); t.add_column(style="white")
        for k,v in entries: t.add_row(f"[{k}]",v)
        console.print(t)
    else:
        c=_c("bold","byellow")
        for k,v in entries: print(f"  {c}[{k}]{A['reset']}  {v}")
    print()

def show_steps(steps, title="Steps"):
    ui_rule(f"📐 {title}","yellow")
    for label,value in steps: ui_step(label, str(value))

def show_ids(names, db, title="Identities Applied"):
    if not names: return
    ui_rule(f"📚 {title}","magenta")
    ui_table(["Identity","Formula"],[(n,db[n]) for n in names if n in db],border_color="magenta")

def show_all_ids():
    print()
    ui_rule("Differentiation Identities","cyan")
    ui_table(["Identity","Formula"],list(DIFF_IDS.items()),border_color="cyan")
    ui_rule("Integration Identities","green")
    ui_table(["Identity","Formula"],list(INTEG_IDS.items()),border_color="green")

def get_function():
    EXAMPLES=["x**3 - 2*x + 1","sin(x)*cos(x)","exp(x**2)","log(x)+sqrt(x)","x**4/(1+x**2)","x*sin(x)"]
    if HAS_RICH:
        console.print(f"  [dim]Examples: {', '.join(EXAMPLES[:4])}[/dim]")
        console.print(f"  [dim]Tip: use ** for powers | available: sin cos tan log exp sqrt[/dim]\n")
    else:
        print(f"  {_c('dim')}Examples: {', '.join(EXAMPLES[:4])}{A['reset']}")
        print(f"  {_c('dim')}Tip: ** for powers | sin cos tan log exp sqrt{A['reset']}\n")
    raw=ui_prompt("Enter f(x)").strip()
    if not raw: return None
    try: return parse_expr(raw,transformations=TRANS,local_dict={"x":x})
    except Exception as e: print(f"  ⚠ Parse error: {e}"); return None

# ─── Workflows ─────────────────────────────────────────────────────────────────
def wf_diff():
    ui_rule("── Differentiation ──","cyan")
    expr=get_function()
    if expr is None: return
    o_str=ui_prompt("Order of derivative","1")
    try: order=max(1,int(o_str))
    except: order=1
    steps,result=build_diff_steps(expr,order)
    show_steps(steps,"Differentiation Steps")
    show_ids(detect_diff(expr),DIFF_IDS)
    ui_panel(f"✔  f'(x) = {sp.pretty(result)}","green")
    if ui_confirm("Show graph?"): plot_diff(expr,result,order)

def wf_indef():
    ui_rule("── Indefinite Integration ──","cyan")
    expr=get_function()
    if expr is None: return
    steps,F,_=build_integ_steps(expr)
    show_steps(steps,"Integration Steps")
    show_ids(detect_integ(expr),INTEG_IDS)
    ui_panel(f"✔  ∫f(x)dx = {sp.pretty(F)} + C","green")
    if ui_confirm("Show graph?"): plot_integ(expr,F)

def wf_def():
    ui_rule("── Definite Integration ──","cyan")
    expr=get_function()
    if expr is None: return
    a_str=ui_prompt("Lower limit a","0")
    b_str=ui_prompt("Upper limit b","1")
    try:
        a_sym=parse_expr(a_str,transformations=TRANS)
        b_sym=parse_expr(b_str,transformations=TRANS)
    except: print("  ⚠ Invalid limits."); return
    steps,F,val=build_integ_steps(expr,definite=True,a=a_sym,b=b_sym)
    show_steps(steps,"Definite Integration Steps")
    show_ids(detect_integ(expr)+["Fundamental Thm"],INTEG_IDS)
    vs=sp.pretty(val) if val is not None else "N/A"
    ui_panel(f"✔  ∫[{a_sym},{b_sym}] f(x)dx = {vs}","green")
    if ui_confirm("Show graph?"): plot_integ(expr,F,a=a_sym,b=b_sym,val=val)

# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    print_banner()
    while True:
        print_menu()
        c=ui_choice("Select option",["1","2","3","4","5"],"1")
        if   c=="1": wf_diff()
        elif c=="2": wf_indef()
        elif c=="3": wf_def()
        elif c=="4": show_all_ids()
        elif c=="5": print("\n  Goodbye! Keep solving!  🎓\n"); break
        print()
        if c!="5" and not ui_confirm("Return to main menu?"):
            print("\n  Goodbye!\n"); break

if __name__=="__main__":
    main()