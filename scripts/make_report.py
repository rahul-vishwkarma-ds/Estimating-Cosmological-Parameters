r"""
make_report.py
==============
The report on the affine and the spline coupling flow: page 1 compares all runs, then one page per run.
Every number and plot comes from the run folders, so the report can be made again after new runs.

    python scripts/make_report.py      # -> report/affine_vs_spline/affine_vs_spline_report.{tex,pdf,md}

Plans that are not completely evaluated are left out. The PDF needs pdflatex. The text of the findings is
written here (FINDINGS): read it again when the numbers change.
"""

import math
import re
import shutil
import subprocess
from datetime import date

import yaml

from cosmo_abi.config import PROJECT_ROOT, Paths
from cosmo_abi.datasets import load_split
from cosmo_abi.experiments import HypothesisPlan, Run
from cosmo_abi.prior import load_prior
from cosmo_abi.simulator import SimulatorConfig

NAME = "affine_vs_spline_report"
OUT_DIR = PROJECT_ROOT / "report" / "affine_vs_spline"
ROOT = "../.."   # from OUT_DIR to the project folder
# run: (name in tables, short name, colour); the first run is the reference of the others
FLOWS = {"r01_affine": ("affine", "A", "affine"),
         "r02_spline": ("spline, CNN of A", "S+", "splineplus"),
         "r03_spline_new_cnn": ("spline, new CNN", "S", "spline")}
METRICS = {   # name in metrics.json: (heading, ideal value, best of several values)
    "correlation": ("Correlation", 1, max), "nrmse": ("NRMSE", 0, min),
    "calibration_error": ("Calib. error", 0, min), "contraction": ("Contraction", 1, max)}
PARAMETERS = {"H0": (r"Hubble constant $H_0$", "Hubble constant H₀"),
              "Omega_m": (r"Matter density $\Omega_m$", "Matter density Ωₘ"),
              "n_s": (r"Spectral index $n_s$", "Spectral index nₛ")}
PLOTS = {   # file in the run folder: (title, explanation)
    "loss": ("Loss", "negative log-likelihood per epoch, training and validation."),
    "evaluation/recovery": ("Recovery", "posterior median and interval vs. true value; r = correlation."),
    "evaluation/calibration_ecdf": (
        "Calibration", "rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors."),
    "evaluation/z_score_contraction": (
        "Contraction vs. z-score", "good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).")}

QUESTION = (
    "Does a spline coupling flow recover the cosmological parameters better than an affine coupling flow? "
    "The project report said yes, clearly. But it used BayesFlow 2.0.4, which standardises sequences wrongly "
    "(the spectra reach the network √256 = 16 times too small; fixed in 2.0.5), and its spline flow "
    "continued with the CNN already trained with the affine flow. Here the spline flow is also trained with "
    "its own new CNN, with both versions, on the data of the report and on newly simulated data.")
FINDINGS = (
    ("The spline flow is not better by itself.",
     "With 2.0.5, affine (A) and spline with a new CNN (S) are almost equal on both data sets."),
    ("With 2.0.4, training a new CNN is unreliable, for both flows.",
     "Three of four such trainings ended with a poor model (correlation for Ωₘ 0.73 to 0.75): both flows on "
     "the data of the report, only the spline flow on the new data. With 2.0.5 all four ended well. The spline "
     "flow that continued with a trained CNN (S+) ended well both times: this explains the result of the "
     "project report."),
    ("Early stopping with patience 50 stopped two trainings too early.",
     "Both are S+ with 2.0.5: the weights are from epoch 43 (NaN losses from epoch 79 on) and epoch 58, and "
     "the posteriors are not calibrated. This is no evidence against S+: trained for all 200 epochs on the "
     "data of the report, it was calibrated, with correlations of 0.984, 0.954 and 0.981."),
    ("Calibration did not reveal the poor models.",
     "Their calibration errors are at most 0.020, as for the good ones, but their posteriors are wide (low "
     "contraction)."))

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype}
\usepackage[margin=1.4cm,top=1.1cm,bottom=1.0cm]{geometry}
\usepackage[table]{xcolor}
\usepackage{amsmath,booktabs,graphicx,tabularx}
\definecolor{accent}{HTML}{1F3A7A}   % headings
\definecolor{affine}{HTML}{D35400}
\definecolor{spline}{HTML}{117A65}
\definecolor{splineplus}{HTML}{7D3C98}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\renewcommand{\arraystretch}{1.1}
\newcommand{\head}[1]{\vspace{5pt}{\large\bfseries\color{accent} #1}\par\vspace{-3pt}{\color{accent}\rule{\linewidth}{0.6pt}}\par\vspace{2pt}}
\newcommand{\fig}[2]{\includegraphics[width=0.80\linewidth]{#1}\\[-1pt]{\footnotesize #2}\par\vspace{7pt}}
\newcommand{\pairplot}[3]{%
\begin{minipage}[t]{0.46\linewidth}\centering\includegraphics[width=\linewidth]{#1}\end{minipage}\hfill
\begin{minipage}[t]{0.46\linewidth}\centering\includegraphics[width=\linewidth]{#2}\end{minipage}\par
{\footnotesize #3}\par\vspace{3pt}}
"""


def tex(text):
    """Plain text -> LaTeX."""
    for old, new in {"_": r"\_", "%": r"\,\%", " \\,": r"\,", "√256": r"$\sqrt{256}$", "Ωₘ": r"$\Omega_m$",
                     "×": r"$\times$", "·": r"\textperiodcentered{}", "σ": r"$\sigma$", "→": r"$\to$",
                     "|z| < 2": r"$|z|<2$", "vs. ": r"vs.\ ", "H₀": "$H_0$", "nₛ": "$n_s$",
                     "log₁₀": r"$\log_{10}$", "P(k)": "$P(k)$", "10⁻⁴": "$10^{-4}$", "–": "--",
                     "r = ": "$r$ = ", "∈": r"$\in$", "~": r"$\sim$"}.items():
        text = text.replace(old, new)
    return re.sub(r"(?<![\w-])-(?=\d)", "$-$", text)   # minus sign


class ReportedRun:
    """One run with everything its page shows."""

    def __init__(self, plan, label):
        self.plan, self.label = plan, label
        self.run = Run(plan.folder / label)
        self.flow, self.short, self.color = FLOWS[label]
        self.metrics, self.info, self.history = self.run.metrics, self.run.info, self.run.history
        self.settings = yaml.safe_load((self.run.dir / "training.yaml").read_text())
        self.epochs = self.settings["epochs"]
        self.path = f"{ROOT}/{plan.folder.relative_to(PROJECT_ROOT).as_posix()}/{label}"

    @property
    def title(self):
        return f"{self.plan.folder.name} / {self.label}"

    def what_happened(self, other):
        loss, val = self.history["loss"], self.history["val_loss"]
        epochs, valid = len(val), [value for value in val if math.isfinite(value)]
        best = min(valid)
        kept = self.info.get("kept_epoch", epochs)   # the epoch of the saved weights
        text = f"The best validation loss was {best:.2f}, at epoch {val.index(best) + 1}. "
        if len(valid) < epochs:
            text += f"From epoch {len(valid) + 1} on the losses were NaN (not a number). "
        if epochs < self.epochs:
            text += (f"Early stopping ended the training at epoch {epochs} of {self.epochs}, before the learning "
                     f"rate had become small; the weights are those of epoch {kept}. ")
        else:
            text += f"All {epochs} epochs were used; the weights are those of epoch {kept}. "
        text += ("Training and validation loss stay close there: no overfitting. "
                 if val[kept - 1] - loss[kept - 1] < 0.1 else
                 "The validation loss is clearly higher than the training loss there: overfitting. ")
        spikes = sum(value > best + 2 for value in valid[50:])
        if spikes:
            text += f"After epoch 50 the validation loss was more than 2 above the best in {spikes} epoch{'s' * (spikes > 1)}. "
        lower = sum(self.metrics["nrmse"][name] < other.metrics["nrmse"][name] for name in PARAMETERS)
        amount = {0: "higher for all three parameters", 3: "lower for all three parameters"}.get(
            lower, f"lower for {lower} of 3 parameters")
        return text + (f"Compared with the run {other.label}, the NRMSE is "
                       f"{amount}.")


def setup_rows(run):
    """(simulator and data, network and training) as lists of (name, text)."""
    sim, prior = SimulatorConfig.from_yaml(), load_prior()
    model = yaml.safe_load((run.run.dir / "model.yaml").read_text())
    train, patience = run.settings, run.settings.get("patience")
    n_test = len(load_split(PROJECT_ROOT / run.plan.data, "test")["H0"])
    seed = run.info["data_seed"]
    network = "new" if not run.info["summary_from"] else "already trained in r01_affine"
    return [
        ("Spectra", f"linear log₁₀ P(k) from CAMB at z = {sim.redshift:g}; {sim.n_k} wavenumbers, "
                    f"log₁₀ k from {sim.log10_k_min:g} to {sim.log10_k_max:g} (h/Mpc)"),
        ("Noise", f"Gaussian on log₁₀ P(k), σ = {sim.noise_sigma}"),
        ("Prior", "uniform: " + ", ".join(
            f"{text.split()[-1]} ∈ [{prior[name].low:g}, {prior[name].high:g}]"
            for name, (_, text) in PARAMETERS.items())),
        ("Data", f"{run.info['n_training']:,} train, {run.info['n_validation']:,} val., {n_test:,} test"),
        ("Folder", f"{run.plan.data} ({'made without a seed' if seed is None else f'seed {seed}'})"),
    ], [
        ("BayesFlow", f"{run.info['versions']['bayesflow']} (Keras {run.info['versions']['keras']}, "
                      f"TensorFlow {run.info['versions']['tensorflow']})"),
        ("Summary net", f"1D CNN, filters {tuple(model['summary_filters'])}, {model['summary_dim']} summaries; "
                        f"{network}"),
        ("Inference net", f"{model['coupling_transform']} coupling flow, depth {model['depth']}, MLP "
                          f"{len(model['subnet_widths'])}×{model['subnet_widths'][0]}, "
                          f"{model['permutation'] or 'no'} permutation"),
        ("Optimiser", f"Adam, batch {train['batch_size']}, gradient clipping {train['clipnorm']}"),
        ("Learning rate", f"warm-up to {train['initial_lr']:g}, then cosine decay to 0"),
        ("Epochs", f"at most {train['epochs']}, " + (
            f"patience {patience}, best weights kept" if patience else "no early stopping")),
        ("Training", f"CPU, {run.info['seconds'] / 60:.0f} min, seed {run.info['seed']}"),
    ]


def cells(runs, name, bold):
    """All metrics of one parameter, for each run; the best run of each metric in bold (none in a tie)."""
    found = []
    for metric, (_, _, better) in METRICS.items():
        texts = [f"{run.metrics[metric][name]:.3f}" for run in runs]
        best = better(texts, key=float)
        found += [bold.format(text) if text == best and texts.count(best) == 1 else text for text in texts]
    return found


# ---------------------------------------------------------------- LaTeX

def tex_metrics(rows, headings):
    """rows: (parameter, runs), or a line of LaTeX; headings: one per run."""
    n = len(headings)
    columns = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{\textbf{{\color{{accent}}{title}}}}}"
                         for title, _, _ in METRICS.values())
    lines = [rf"\begin{{tabular}}{{@{{}}l{'c' * n * len(METRICS)}@{{}}}}", f" & {columns} \\\\",
             r"\textbf{\color{accent}Parameter} & " + " & ".join(headings * len(METRICS)) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(row if isinstance(row, str) else
                     f"{PARAMETERS[row[0]][0]} & " + " & ".join(cells(row[1], row[0], r"\textbf{{{}}}")) + r" \\")
    ideal = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{\textit{{{value}}}}}" for _, value, _ in METRICS.values())
    return "\n".join([*lines, r"\midrule", rf"\textit{{ideal value}} & {ideal} \\", r"\bottomrule",
                      r"\end{tabular}"])


def tex_first_page(groups):
    rows = []
    for runs in groups:
        rows.append(rf"\multicolumn{{{1 + len(FLOWS) * len(METRICS)}}}{{@{{}}l}}{{\textit{{{tex(plan_text(runs[0]))}}}}} \\")
        rows += [(name, runs) for name in PARAMETERS]
        rows.append(r"\addlinespace[3pt]")
    legend = [rf"{{\color{{{color}}}\textbf{{{short}}}}}" for _, short, color in FLOWS.values()]
    names = ", ".join(f"{symbol} = {name}" for symbol, (name, _, _) in zip(legend, FLOWS.values(), strict=True))
    findings = "\n\n\\vspace{2pt}\n".join(
        rf"\textbf{{\color{{accent}}{tex(title)}}} {tex(text)}" for title, text in FINDINGS)

    def plots(file, shown):
        return "\n".join(rf"\pairplot{{{runs[0].path}/evaluation/{file}.png}}{{{runs[-1].path}/evaluation/{file}.png}}"
                         rf"{{{tex(plan_text(runs[0]))}}}" for runs in shown)

    return rf"""
{{\LARGE\bfseries\color{{accent}} Coupling Flow: {{\color{{affine}}Affine}} vs.\ {{\color{{spline}}Spline}}}}\par\vspace{{2pt}}
{{\small Rahul Vishwkarma \textperiodcentered{{}} Simulation-based inference project with Maria Levina, TU Dortmund University \textperiodcentered{{}} {date.today():%-d %B %Y}}}

\head{{Question}}
\small
{tex(QUESTION)}

\head{{Test-set comparison \normalsize\mdseries(1,000 test spectra, 1,000 posterior draws each)}}
\setlength{{\tabcolsep}}{{3.6pt}}
{tex_metrics(rows[:-1], legend)}

\vspace{{2pt}}
{{\footnotesize {names}; bold = best. Correlation of posterior mean and true value; NRMSE = error / prior range; contraction = 1 $-$ posterior variance / prior variance. One training per setting: descriptive results, no claim of statistical significance.}}

\head{{Findings}}
{findings}

\head{{Recovery \normalsize\mdseries(affine left, spline with new CNN right; panels $H_0$, $\Omega_m$, $n_s$)}}
\begingroup\centering
{plots("recovery", groups[:2])}
\endgroup

\head{{Calibration \normalsize\mdseries(affine left, spline with new CNN right; inside the grey band = calibrated)}}
\begingroup\centering
{plots("calibration_ecdf", groups[:1])}
\endgroup
"""


def tex_run_page(run, other, number, total):
    def rows(pairs):
        return "\n".join(rf"{tex(name)} & {tex(text)} \\" for name, text in pairs)

    data, network = setup_rows(run)
    headings = [rf"{{\color{{{run.color}}}{run.short}}}", other.short]
    figures = "\n".join(rf"\fig{{{run.path}/{file}.png}}{{\textbf{{{tex(title)}:}} {tex(text)}}}"
                        for file, (title, text) in PLOTS.items())
    return rf"""
\newpage
{{\LARGE\bfseries\color{{accent}} Run {number} of {total}: {{\color{{{run.color}}}{tex(run.title)}}}}}\par\vspace{{2pt}}
{{\small {tex(plan_text(run))} \textperiodcentered{{}} coupling flow: {run.flow}}}

\head{{Setup}}
\footnotesize
\begin{{minipage}}[t]{{0.485\linewidth}}
\begin{{tabularx}}{{\linewidth}}[t]{{@{{}}lL@{{}}}}
\multicolumn{{2}}{{@{{}}l}}{{\textbf{{\color{{accent}}Simulator and data}}}} \\
\midrule
{rows(data)}
\bottomrule
\end{{tabularx}}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.485\linewidth}}
\begin{{tabularx}}{{\linewidth}}[t]{{@{{}}lL@{{}}}}
\multicolumn{{2}}{{@{{}}l}}{{\textbf{{\color{{accent}}Network and training}}}} \\
\midrule
{rows(network)}
\bottomrule
\end{{tabularx}}
\end{{minipage}}

\head{{Evaluation \normalsize\mdseries(1,000 test spectra, 1,000 posterior draws each)}}
\setlength{{\tabcolsep}}{{5pt}}
{tex_metrics([(name, (run, other)) for name in PARAMETERS], headings)}

\vspace{{2pt}}
{{\scriptsize\color{{black!60}}{run.short} = this run ({run.flow}); {other.short} = {tex(other.label)} ({other.flow}).}}

\vspace{{4pt}}
\small \textbf{{\color{{accent}}What happened.}} {tex(run.what_happened(other))}

\head{{Training and diagnostics on the test set \normalsize\mdseries(panels: $H_0$, $\Omega_m$, $n_s$)}}
\begingroup\centering
{figures}
\endgroup
"""


# ---------------------------------------------------------------- Markdown

def md_metrics(runs):
    header = " | ".join(f"{title} {run.short}" for title, _, _ in METRICS.values() for run in runs)
    lines = [f"| Parameter | {header} |", "|---|" + "---:|" * len(runs) * len(METRICS)]
    lines += [f"| {PARAMETERS[name][1]} | " + " | ".join(cells(runs, name, "**{}**")) + " |" for name in PARAMETERS]
    ideal = " | ".join(f"*{value}*" for _, value, _ in METRICS.values() for _ in runs)
    return "\n".join([*lines, f"| *ideal value* | {ideal} |"])


def markdown(groups):
    parts = ["# Coupling flow: affine vs. spline",
             "Rahul Vishwkarma · Simulation-based inference project with Maria Levina, TU Dortmund University · "
             f"{date.today():%-d %B %Y}",
             f"PDF: [{NAME}.pdf]({NAME}.pdf). Made by `scripts/make_report.py`.",
             "## Question", QUESTION,
             "## Test-set comparison",
             "1,000 test spectra, 1,000 posterior draws each. "
             + ", ".join(f"{short} = {name}" for name, short, _ in FLOWS.values()) + "; bold = best. "
             "One training per setting: descriptive results, no claim of statistical significance."]
    for runs in groups:
        parts += [f"**{plan_text(runs[0])}**", md_metrics(runs)]
    parts.append("## Findings")
    parts += [f"**{title}** {text}" for title, text in FINDINGS]
    runs = with_reference(groups)
    for number, (run, other) in enumerate(runs, start=1):
        setup = "\n".join(f"| {name} | {text} |" for part in setup_rows(run) for name, text in part)
        parts += ["---", f"## Run {number} of {len(runs)}: `{run.title}`", "| | |\n|---|---|\n" + setup,
                  md_metrics((run, other)),
                  f"{run.short} = this run ({run.flow}); {other.short} = {other.label} ({other.flow}).",
                  f"**What happened.** {run.what_happened(other)}"]
        for file, (title, text) in PLOTS.items():
            parts += [f"![{title}]({run.path}/{file}.png)", f"**{title}:** {text}"]
    return "\n\n".join(parts) + "\n"


def plan_text(run):
    data = "data of the project report" if run.info["data_seed"] is None else "newly simulated data"
    return f"BayesFlow {run.info['versions']['bayesflow']}, {data}"


def with_reference(groups):
    """(run, run to compare it with): the affine run with the fair spline run, the others with affine."""
    return [(run, runs[-1] if run is runs[0] else runs[0]) for runs in groups for run in runs]


def main():
    plans = [HypothesisPlan.from_folder(path.parent)
             for path in sorted(Paths.from_yaml().experiments_dir.glob("*/hypothesis.yaml"))]
    groups = [[ReportedRun(plan, label) for label in FLOWS] for plan in plans
              if all(Run(plan.folder / label).is_evaluated for label in FLOWS)]
    groups.sort(key=lambda runs: runs[0].info["data_seed"] is not None)   # the data of the report first
    if not groups:
        raise SystemExit("no plan is completely evaluated")
    runs = with_reference(groups)
    pages = [tex_run_page(run, other, i, len(runs)) for i, (run, other) in enumerate(runs, start=1)]
    source = "\n".join([f"% Source of {NAME}.pdf, made by scripts/make_report.py: change it there.", PREAMBLE,
                        r"\begin{document}", tex_first_page(groups), *pages, r"\end{document}", ""])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{NAME}.tex").write_text(source)
    (OUT_DIR / f"{NAME}.md").write_text(markdown(groups))
    if shutil.which("pdflatex") is None:
        raise SystemExit("pdflatex not found: no PDF")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{NAME}.tex"],
                            cwd=OUT_DIR, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise SystemExit(result.stdout[-2000:])
    for ending in ("aux", "log"):
        (OUT_DIR / f"{NAME}.{ending}").unlink()
    print(f"{OUT_DIR / NAME}.pdf: {len(runs)} runs")


if __name__ == "__main__":
    main()
