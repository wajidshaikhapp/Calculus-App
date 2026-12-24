import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication, parse_expr, standard_transformations,
)

st.set_page_config(page_title="AI Calculus Tutor", page_icon="📘", layout="wide")

x = sp.Symbol("x", real=True)

NAMES = {
    "x": x, "pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs,
}


COLORS = ["#E4572E", "#1F77D0", "#17A35B", "#8E44AD"]
CONSTANTS = {k: sp.Symbol(k, real=True) for k in "abck"}


def parse(text, extra=None):
    """Turn user text into a SymPy expression, allowing only known names."""
    names = {**NAMES, **(extra or {})}
    text = text.strip()
    if not text or len(text) > 200:
        raise ValueError("Enter an expression of 1 to 200 characters.")
    # parse_expr uses eval internally, so filter the input first
    if not re.fullmatch(r"[A-Za-z0-9+\-*/^().,! ]+", text) or re.search(r"\.\s*[A-Za-z]", text):
        raise ValueError("The input has characters that are not allowed.")
    unknown = set(re.findall(r"[A-Za-z]+", text)) - set(names)
    if unknown:
        raise ValueError(f"Unknown name: {', '.join(sorted(unknown))}. Write x*sin(x), not xsin(x).")
    rules = standard_transformations + (implicit_multiplication, convert_xor)
    return parse_expr(text, local_dict=names, transformations=rules)


def evaluate(expr, values):
    """Evaluate on an array; undefined or complex points become NaN."""
    try:
        func = sp.lambdify(x, expr, modules=["numpy"])
        with np.errstate(all="ignore"):
            y = np.asarray(func(values.astype(complex)), dtype=complex)
        y = np.broadcast_to(y, values.shape)
        real = np.where(np.abs(y.imag) < 1e-9, y.real, np.nan)
        real[~np.isfinite(real)] = np.nan
        return real
    except Exception:
        return np.full(values.shape, np.nan)


def plot(curves, limit, points=(), shade=None):
    values = np.linspace(-limit, limit, 1000)
    fig = go.Figure()
    for name, expr in curves:
        fig.add_trace(go.Scatter(x=values, y=evaluate(expr, values), name=name))
    if shade:
        expr, a, b = shade
        xs = np.linspace(a, b, 400)
        fig.add_trace(go.Scatter(x=xs, y=evaluate(expr, xs), fill="tozeroy", name="area"))
    for name, px, py in points:
        fig.add_trace(go.Scatter(x=[px], y=[py], mode="markers", marker_size=11, name=name))
    # keep asymptotes from flattening the graph
    finite = evaluate(curves[0][1], values)
    finite = finite[np.isfinite(finite)]
    if finite.size and np.ptp(finite) > 100:
        low, high = np.percentile(finite, [5, 95])
        fig.update_yaxes(range=[low - 5, high + 5])
    fig.update_traces(line_width=3, selector=dict(mode="lines"))
    fig.update_layout(xaxis_title="x", yaxis_title="y", hovermode="x unified", colorway=COLORS)
    st.plotly_chart(fig, width="stretch")


def show(label, expr):
    st.latex(label + " = " + sp.latex(expr))


def graph_lab(limit):
    """Desmos-style playground: several curves, constants, tracing and animation."""
    st.header("Graph lab")
    st.caption("Use x and the constants a, b, c, k, for example a*sin(b*x) + c. "
               "Drag the graph to move it, scroll to zoom, click a legend name to hide a curve.")
    defaults = ["a*sin(b*x) + c", "a*x^2 + c", "", ""]
    curves = []
    for i, default in enumerate(defaults):
        col1, col2 = st.columns([8, 1])
        text = col1.text_input(f"Function {i + 1}", default, key=f"fn{i}")
        color = col2.color_picker("Colour", COLORS[i], key=f"color{i}")
        if text.strip():
            try:
                curves.append((f"y{i + 1} = {text}", parse(text, CONSTANTS), color))
            except Exception as e:
                st.error(f"Function {i + 1}: {e}")
    if not curves:
        st.info("Type a function to start graphing.")
        return

    used = set().union(*(expr.free_symbols for _, expr, _ in curves))
    used = sorted(used - {x}, key=str)
    values = {}
    for col, sym in zip(st.columns(max(len(used), 1)), used):
        values[sym] = col.slider(f"Constant {sym}", -10.0, 10.0, 1.0, 0.1)

    col1, col2, col3 = st.columns(3)
    point = col1.slider("Move point along y1", -float(limit), float(limit), 1.0, 0.1)
    tangent = col2.checkbox("Show tangent at the point", True)
    slopes = col2.checkbox("Show derivative curves")
    animate = col3.selectbox("Animate a constant", ["none"] + [str(s) for s in used])

    xs = np.linspace(-limit, limit, 800)

    def lines(vals):
        traces = []
        for name, expr, color in curves:
            g = expr.subs(vals)
            traces.append(go.Scatter(x=xs, y=evaluate(g, xs), name=name,
                                     line=dict(color=color, width=3)))
            if slopes:
                traces.append(go.Scatter(x=xs, y=evaluate(sp.diff(g, x), xs),
                                         name=f"slope of {name}",
                                         line=dict(color=color, width=2, dash="dot")))
        g = curves[0][1].subs(vals)
        at = np.array([point])
        y0 = evaluate(g, at)[0]
        m = evaluate(sp.diff(g, x), at)[0]
        traces.append(go.Scatter(x=[point], y=[y0], mode="markers", name="point",
                                 marker=dict(size=14, color="#FFB000",
                                             line=dict(width=2, color="black"))))
        if tangent:
            traces.append(go.Scatter(x=xs, y=y0 + m * (xs - point), name="tangent",
                                     line=dict(color="#FFB000", width=2, dash="dash")))
        return traces, y0, m

    traces, y0, m = lines(values)
    fig = go.Figure(traces)
    fig.update_layout(height=650, dragmode="pan", uirevision="lab",
                      legend=dict(orientation="h"))
    fig.update_xaxes(range=[-limit, limit], zeroline=True, zerolinewidth=2,
                     zerolinecolor="gray")
    fig.update_yaxes(range=[-limit, limit], zeroline=True, zerolinewidth=2,
                     zerolinecolor="gray")

    if animate != "none":
        sym = CONSTANTS[animate]
        fig.frames = [go.Frame(data=lines({**values, sym: v})[0])
                      for v in np.linspace(-5, 5, 41)]
        play = dict(frame=dict(duration=100, redraw=False), transition=dict(duration=0))
        fig.update_layout(updatemenus=[dict(
            type="buttons", x=0, y=1.12, buttons=[
                dict(label=f"Play {animate} from -5 to 5", method="animate",
                     args=[None, play]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(mode="immediate")]),
            ])])

    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
    col1, col2 = st.columns(2)
    col1.metric("y1 at the point", f"{y0:.4g}" if np.isfinite(y0) else "undefined")
    col2.metric("Slope at the point", f"{m:.4g}" if np.isfinite(m) else "undefined")


st.markdown(
    """
    <div style="background: linear-gradient(90deg, #6A1B9A, #1565C0, #00796B, #C2410C);
                padding: 1.5rem; border-radius: 14px; text-align: center; margin-bottom: 1rem;">
        <h1 style="color: white; margin: 0; padding: 0;">📘 AI Calculus Tutor</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

section = st.sidebar.radio("Section", ["Calculus topics", "Graph lab"])
if section == "Graph lab":
    graph_lab(st.sidebar.slider("Graph range", 1, 20, 10))
    st.stop()

topic = st.sidebar.radio(
    "Topic",
    ["Limits", "Derivatives", "Tangent line", "Curve analysis", "Integrals", "Taylor series"],
)
limit = st.sidebar.slider("Graph range", 1, 20, 5)
st.sidebar.caption("Examples: x^3 - 3x, sin(x)/x, exp(-x^2), ln(x), sqrt(x), 1/x")

text = st.text_input("f(x)", "x^3 - 3x")

try:
    f = parse(text)
    show("f(x)", f)

    if topic == "Limits":
        a = parse(st.text_input("x approaches (use oo for infinity)", "0"))
        if a in (sp.oo, -sp.oo):
            show(r"\lim_{x \to " + sp.latex(a) + "} f(x)", sp.limit(f, x, a))
        else:
            left = sp.limit(f, x, a, "-")
            right = sp.limit(f, x, a, "+")
            show(r"\text{Left-hand limit}", left)
            show(r"\text{Right-hand limit}", right)
            if left == right:
                st.success(f"The limit is {left}")
            else:
                st.warning("The one-sided limits differ, so the limit does not exist.")
        st.info("A limit is the value f(x) gets close to, even if f is not defined there.")
        plot([("f(x)", f)], limit)

    elif topic == "Derivatives":
        n = st.number_input("Order of derivative", 1, 5, 1)
        d = sp.simplify(sp.diff(f, x, int(n)))
        show(f"f^{{({int(n)})}}(x)", d)
        st.info("The first derivative is the slope. The second describes how the curve bends.")
        plot([("f(x)", f), ("derivative", d)], limit)

    elif topic == "Tangent line":
        a = parse(st.text_input("Point x = a", "1"))
        y0 = sp.simplify(f.subs(x, a))
        m = sp.simplify(sp.diff(f, x).subs(x, a))
        if not (y0.is_finite and y0.is_real and m.is_finite and m.is_real):
            st.warning("There is no ordinary tangent line at this point.")
        else:
            line = y0 + m * (x - a)
            st.write("Slope m = f'(a), and the line is y = f(a) + m(x − a).")
            show("m", m)
            show("y", sp.expand(line))
            plot([("f(x)", f), ("tangent", line)], limit, [("point", float(a), float(y0))])

    elif topic == "Curve analysis":
        d1 = sp.simplify(sp.diff(f, x))
        d2 = sp.simplify(sp.diff(d1, x))
        show("f'(x)", d1)
        show("f''(x)", d2)
        st.write(f"Critical points where f'(x) = 0, searched between {-limit} and {limit}:")
        domain = continuous_domain(f, x, sp.Interval(-limit, limit))
        roots = sp.solveset(d1, x, domain)
        points = []
        if d1 == 0:
            st.write("f is constant, so every point is critical.")
        elif not isinstance(roots, sp.FiniteSet) and roots != sp.S.EmptySet:
            st.warning("These critical points could not be solved exactly. Use the graph.")
        elif roots == sp.S.EmptySet:
            st.write("None found.")
        else:
            for r in sorted(roots, key=float):
                y0, curve = f.subs(x, r), d2.subs(x, r).evalf()
                if curve.is_positive:
                    kind = "local minimum"
                elif curve.is_negative:
                    kind = "local maximum"
                else:
                    kind = "second derivative test is inconclusive"
                st.write(f"x = {r}, f(x) = {sp.simplify(y0)}: {kind}")
                points.append((kind, float(r), float(y0)))
        st.caption("Points where f' is undefined, such as the corner of abs(x), are not listed.")
        plot([("f(x)", f), ("f'(x)", d1)], limit, points)

    elif topic == "Integrals":
        F = sp.integrate(f, x)
        if F.has(sp.Integral):
            st.warning("No closed-form antiderivative was found.")
        else:
            show(r"\int f(x)\,dx", F)
            st.caption("Add a constant C to this result.")
        col1, col2 = st.columns(2)
        a = parse(col1.text_input("Lower limit a", "0"))
        b = parse(col2.text_input("Upper limit b", "2"))
        if not (a.is_finite and b.is_finite and a.is_real and b.is_real):
            raise ValueError("Use finite real numbers for a and b.")
        low, high = sorted([a, b], key=float)
        domain = continuous_domain(f, x, sp.Interval(low, high))
        if domain != sp.Interval(low, high):
            st.warning("f is undefined or discontinuous on this interval (an improper integral), "
                       "so it is not evaluated here.")
            plot([("f(x)", f)], limit)
        else:
            area = sp.Integral(f, (x, a, b))
            value = area.evalf()
            st.latex(sp.latex(area) + r" \approx " + sp.latex(sp.N(value, 8)))
            st.info("This is signed area: parts below the x-axis count as negative.")
            plot([("f(x)", f)], limit, shade=(f, float(a), float(b)))

    else:
        a = parse(st.text_input("Expand about x = a", "0"))
        n = st.slider("Highest power", 1, 10, 5)
        terms, d = [], f
        for k in range(n + 1):
            c = d.subs(x, a)
            if not (c.is_finite and c.is_real):
                raise ValueError("f or one of its derivatives is undefined at this point.")
            terms.append(c / sp.factorial(k) * (x - a) ** k)
            d = sp.diff(d, x)
        poly = sp.Add(*terms)
        show("T(x)", poly)
        st.info("Raise the power and watch the polynomial follow f(x) over a wider interval.")
        plot([("f(x)", f), ("Taylor polynomial", poly)], limit)

except Exception as e:
    st.error("This could not be calculated. Check the expression and the values entered.")
    st.caption(str(e))