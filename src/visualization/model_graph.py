"""Conceptual path diagram for the primary trial-level joint mediation model.

This is a hand-crafted Graphviz path diagram (not the raw PyMC computational
graph).  It mirrors the equations of
``src/models/joint_model_basal_delta_go_trial_theta.py``:

    theta_z ~ Normal(mu_theta, sigma_trial)              # trial level
        eta_theta = alpha_theta_subject[cell]
                  + a_intv*intv + a_tmom*tmom2 + a_inter*intv*tmom2
                  + a_basal*basal                        # latent cell-mean theta
        mu_theta  = eta_theta[trial_cell] + a_exp_subject[trial_subj]*exp_z

    delta_z ~ Normal(mu_delta, sigma_delta)              # cell level (28 cells)
        mu_delta  = alpha_delta_subject[cell]
                  + b_theta*eta_theta
                  + c_intv*intv + c_tmom*tmom2 + c_inter*intv*tmom2
                  + c_basal*basal

    indirect_intv = a_intv * b_theta
    total_intv    = a_intv * b_theta + c_intv

Notes
-----
- The mediation slope ``b_theta`` links the *latent cell-mean* theta
  ``eta_theta`` (not the observed trial-level ``theta_z``) to the behavioural
  outcome, which is the whole point of the "different pooling by data type"
  design.
- The three dashed plates (``trial i``, ``cell c``, ``subject j``) mark the
  level at which each quantity lives: theta pools over every GO trial, delta
  over the 28 subject x intervention cells, and the random effects over the 14
  subjects.  They are drawn as sibling clusters (Graphviz cannot cleanly nest
  plates), which is enough to read the pooling.
- Rendering requires the Graphviz ``dot`` binary on PATH (the Python
  ``graphviz`` package only provides the API).  The raw ``.dot`` source is
  always written even when the binary is missing, so the figure can be
  rendered later with any Graphviz tool.

Usage
-----
    python src/visualization/model_graph.py
"""

from pathlib import Path

from graphviz import Digraph

try:
    from graphviz import ExecutableNotFound
except ImportError:  # pragma: no cover - older graphviz versions
    from graphviz.backend import ExecutableNotFound

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIGS_DIR = REPO_ROOT / "figs"

# Edge colours
C_A = "#1F4E79"   # a-path (neural equation)
C_B = "#1E7A34"   # b-path (mediation)
C_C = "#A6192E"   # c-path (direct effects)
C_RE = "#666666"  # subject random effects
C_LK = "#444444"  # likelihood links

FILL_PRED = "#F2F2F2"
FILL_OUT = "#EAF2F8"
FILL_MEDIATOR = "#E8F6EC"
FILL_PLATE_TRIAL = "#EAF2F8"
FILL_PLATE_CELL = "#FBF6E9"
FILL_PLATE_SUBJ = "#F4ECF7"


def _sub(base: str, subscript: str | None = None) -> str:
    """Return an HTML-like graphviz label with an optional <SUB>script."""
    if subscript is None:
        return f"<{base}>"
    return f"<{base}<SUB>{subscript}</SUB>>"


def build_graph() -> Digraph:
    """Build the conceptual path diagram for the primary model."""
    g = Digraph(
        "joint_model_trial_theta",
        comment="Trial-level theta / cell-level delta joint mediation model",
    )
    g.attr(
        rankdir="TB",
        splines="spline",
        fontname="Helvetica",
        fontsize="14",
        nodesep="0.35",
        ranksep="0.7",
        dpi="300",
        label="Trial-level theta -> cell-level delta mediation model",
        labelloc="t",
    )
    g.node_attr.update(fontname="Helvetica", fontsize="11")
    g.edge_attr.update(fontname="Helvetica", fontsize="10")

    # --- Cell-level plate: predictors, latent mediator, outcome -------------
    with g.subgraph(name="cluster_cell") as plate:
        plate.attr(
            label="cell c   (28 = 14 subjects x 2 interventions)",
            style="rounded,dashed,filled",
            fillcolor=FILL_PLATE_CELL,
            color="#C9A227",
            penwidth="1.0",
            fontname="Helvetica",
            fontsize="11",
            labeljust="r",
        )
        for node_id, label in (
            ("intv", "intv"),
            ("tmom2", "tmom2"),
            ("inter", "intv x tmom2"),
            ("basal", "basal"),
        ):
            plate.node(
                node_id,
                label=label,
                shape="box",
                style="filled",
                fillcolor=FILL_PRED,
                color="#555555",
            )
        plate.node(
            "eta_theta",
            label=_sub("eta", "theta"),
            shape="box",
            style="filled,rounded",
            fillcolor=FILL_MEDIATOR,
            color=C_B,
            penwidth="1.4",
        )
        plate.node(
            "mu_delta",
            label=_sub("mu", "delta"),
            shape="box",
            style="rounded",
            color=C_C,
            penwidth="1.2",
        )
        plate.node(
            "delta_z",
            label=_sub("delta", "z"),
            shape="ellipse",
            style="filled",
            fillcolor=FILL_OUT,
            color=C_C,
        )


    # --- Trial-level plate: expectancy, linear predictor, outcome -----------
    with g.subgraph(name="cluster_trial") as plate:
        plate.attr(
            label="trial i   (all GO trials, ~5,079)",
            style="rounded,dashed,filled",
            fillcolor=FILL_PLATE_TRIAL,
            color="#5B9BD5",
            penwidth="1.0",
            fontname="Helvetica",
            fontsize="11",
            labeljust="l",
        )
        plate.node(
            "exp",
            label=_sub("exp", "z"),
            shape="box",
            style="filled",
            fillcolor=FILL_PRED,
            color="#555555",
        )
        plate.node(
            "mu_theta",
            label=_sub("mu", "theta"),
            shape="box",
            style="rounded",
            color=C_A,
            penwidth="1.2",
        )
        plate.node(
            "theta_z",
            label=_sub("theta", "z"),
            shape="ellipse",
            style="filled",
            fillcolor=FILL_OUT,
            color=C_A,
        )

    # --- Subject plate: random intercepts / slopes --------------------------
    with g.subgraph(name="cluster_subject") as plate:
        plate.attr(
            label="subject j   (14)",
            style="rounded,dashed,filled",
            fillcolor=FILL_PLATE_SUBJ,
            color="#8E7CC3",
            penwidth="1.0",
            fontname="Helvetica",
            fontsize="11",
            labeljust="l",
        )
        plate.node(
            "alpha_theta_subject",
            label=_sub("alpha", "theta, j"),
            shape="ellipse",
            style="filled",
            fillcolor="#FFFFFF",
            color=C_RE,
        )
        plate.node(
            "a_exp_subject",
            label=_sub("a", "exp, j"),
            shape="ellipse",
            style="filled",
            fillcolor="#FFFFFF",
            color=C_RE,
        )
        plate.node(
            "alpha_delta_subject",
            label=_sub("alpha", "delta, j"),
            shape="ellipse",
            style="filled",
            fillcolor="#FFFFFF",
            color=C_RE,
        )


    # --- a-path (theta equation) --------------------------------------------
    g.edge("intv", "eta_theta", label=_sub("a", "intv"), color=C_A)
    g.edge("tmom2", "eta_theta", label=_sub("a", "tmom"), color=C_A)
    g.edge("inter", "eta_theta", label=_sub("a", "inter"), color=C_A)
    g.edge("basal", "eta_theta", label=_sub("a", "basal"), color=C_A)
    g.edge("alpha_theta_subject", "eta_theta", label="1", color=C_RE)
    g.edge("eta_theta", "mu_theta", label=_sub("eta", "theta[cell]"), color=C_A)
    g.edge("exp", "mu_theta", label=_sub("a", "exp, j"), color=C_A)
    g.edge("a_exp_subject", "exp", color=C_RE, style="dotted",
           label="slope", fontsize="9")
    g.edge("mu_theta", "theta_z", label=_sub("sigma", "trial"),
           color=C_LK, style="dashed")

    # --- b + c' path (delta equation) ---------------------------------------
    g.edge("eta_theta", "mu_delta", label=_sub("b", "theta"),
           color=C_B, penwidth="2.2")
    g.edge("intv", "mu_delta", label=_sub("c", "intv"), color=C_C)
    g.edge("tmom2", "mu_delta", label=_sub("c", "tmom"), color=C_C)
    g.edge("inter", "mu_delta", label=_sub("c", "inter"), color=C_C)
    g.edge("basal", "mu_delta", label=_sub("c", "basal"), color=C_C)
    g.edge("alpha_delta_subject", "mu_delta", label="1", color=C_RE)
    g.edge("mu_delta", "delta_z", label=_sub("sigma", "delta"),
           color=C_LK, style="dashed")


    # --- Derived effects, note and legend -----------------------------------
    g.node(
        "derived",
        shape="box",
        style="rounded,dashed",
        color="#444444",
        label=(
            "<"
            "<B>Derived effects</B><BR/>"
            "indirect<SUB>intv</SUB> = a<SUB>intv</SUB> x b<SUB>theta</SUB><BR/>"
            "total<SUB>intv</SUB> = a<SUB>intv</SUB> x b<SUB>theta</SUB> "
            "+ c<SUB>intv</SUB>"
            ">"
        ),
    )
    g.node(
        "note",
        shape="plaintext",
        fontsize="9",
        label=(
            "<"
            "<I>delta depends on eta<SUB>theta</SUB> (latent cell-mean theta), "
            "not the observed theta<SUB>z</SUB></I>"
            ">"
        ),
    )
    g.node(
        "legend",
        shape="plaintext",
        fontsize="9",
        label=(
            "<"
            "<B>Legend</B><BR/>"
            '<FONT COLOR="#1F4E79">blue</FONT> a-path (neural)<BR/>'
            '<FONT COLOR="#1E7A34">green</FONT> b-path (mediation)<BR/>'
            '<FONT COLOR="#A6192E">red</FONT> c-path (direct)<BR/>'
            '<FONT COLOR="#666666">grey</FONT> subject random effects'
            ">"
        ),
    )

    # --- Layout helpers ------------------------------------------------------
    with g.subgraph() as same_rank:
        same_rank.attr(rank="same")
        for node_id in ("legend", "note", "derived"):
            same_rank.node(node_id)

    g.edge("delta_z", "derived", style="invis")
    g.edge("derived", "note", style="invis")

    return g


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    g = build_graph()

    base = FIGS_DIR / "joint_model_trial_theta"
    dot_path = base.with_suffix(".dot")
    dot_path.write_text(g.source, encoding="utf-8")
    print(f"Wrote DOT source -> {dot_path}")

    rendered_any = False
    for fmt in ("svg", "pdf", "png"):
        try:
            out = g.render(filename=str(base), format=fmt, cleanup=True)
            print(f"Rendered {fmt} -> {out}")
            rendered_any = True
        except ExecutableNotFound as exc:
            print(
                "Graphviz 'dot' binary not found on PATH. "
                "Install Graphviz (e.g. 'sudo apt-get install graphviz' or "
                "'conda install -c conda-forge graphviz') and re-run."
            )
            print(f"  ({exc})")
            break

    if rendered_any:
        print("Done.")


if __name__ == "__main__":
    main()

