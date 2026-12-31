import os
import joblib
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "linearModel.pkl"))

# IMPORTANT: these codes must match the encoding used in your training notebook.
# The values below assume scikit-learn's LabelEncoder (alphabetical order).
CHOICES = {
    "Fuel_Type": {"CNG": 0, "Diesel": 1, "LPG": 2, "Petrol": 3},
    "Transmission": {"Automatic": 0, "Manual": 1},
    "Owner_Type": {"First": 0, "Fourth and above": 1, "Second": 2, "Third": 3},
    # Fill these to get name dropdowns, e.g. {"Audi": 1, "BMW": 2}
    "Brand": {},
    "Model": {},
}

# name: (label, min, max, example)
FIELDS = {
    "Brand": ("Brand code", 0, 10000, 10),
    "Model": ("Model code", 0, 10000, 50),
    "Year": ("Year of manufacture", 1990, 2026, 2018),
    "Kilometers_Driven": ("Kilometres driven", 0, 1000000, 40000),
    "Fuel_Type": ("Fuel type", 0, 10, 1),
    "Transmission": ("Transmission", 0, 10, 1),
    "Owner_Type": ("Owner", 0, 10, 0),
    "Mileage": ("Mileage (kmpl)", 0, 50, 18),
    "Engine": ("Engine (cc)", 500, 7000, 1497),
    "Power": ("Power (bhp)", 20, 700, 100),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CarWorth: used car price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;700;800&display=swap" rel="stylesheet">
<style>
:root{--ink:#10243e;--road:#1c3557;--line:#ffc93c;--paper:#f3f6fa;--mute:#5a6b82}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{font-family:Barlow,system-ui,sans-serif;background:var(--paper);color:var(--ink);line-height:1.5}
.wrap{max-width:1100px;margin:auto;padding:0 20px}
header{background:var(--ink);color:#fff;overflow:hidden}
nav{display:flex;justify-content:space-between;padding:20px 0;font-weight:800;font-size:1.3rem}
nav a{color:var(--line);font-size:1rem;font-weight:500}
.hero{display:grid;grid-template-columns:1fr 1.1fr;gap:30px;align-items:center;padding:30px 0}
h1{font-size:clamp(2.4rem,5vw,4rem);line-height:1.05;font-weight:800}
.hero p{color:#c3d0e3;margin:16px 0 24px;max-width:42ch}
.btn{display:inline-block;background:var(--line);color:var(--ink);border:0;border-radius:8px;padding:14px 28px;font:700 1.05rem Barlow,sans-serif;text-decoration:none;cursor:pointer}
svg{width:100%;height:auto;display:block}
.road{height:14px;background:repeating-linear-gradient(90deg,var(--line) 0 50px,var(--road) 50px 80px)}
main{display:grid;grid-template-columns:2fr 1fr;gap:28px;padding:48px 20px;align-items:start}
form{display:grid;grid-template-columns:1fr 1fr;gap:18px;background:#fff;padding:28px;border-radius:16px;border:1px solid #dbe3ee}
h2,.full{grid-column:1/-1}
label{font-weight:500;font-size:.95rem}
input,select{display:block;width:100%;margin-top:6px;padding:12px;border:1px solid #c5d1e0;border-radius:8px;font:inherit;background:#fff;color:var(--ink)}
:focus-visible{outline:3px solid #2f7de1;outline-offset:2px}
aside{position:sticky;top:20px;background:var(--road);color:#fff;border-radius:16px;padding:28px}
.price{font-size:clamp(2rem,4vw,2.8rem);font-weight:800;color:var(--line);margin:8px 0;overflow-wrap:anywhere}
aside p{color:#c3d0e3}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;padding-bottom:48px}
.tiles svg{width:56px;margin-bottom:10px;fill:none;stroke:var(--road);stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
footer{background:var(--ink);color:#c3d0e3;text-align:center;padding:22px}
@media(max-width:780px){.hero,main,.tiles{grid-template-columns:1fr}form{grid-template-columns:1fr;padding:20px}aside{position:static}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <nav>CarWorth <a href="#estimate">Estimate price</a></nav>
    <div class="hero">
      <div>
        <h1>What is your car worth today?</h1>
        <p>Enter a few details about the car and get an instant resale estimate from a trained regression model.</p>
        <a class="btn" href="#estimate">Estimate price</a>
      </div>
      <svg viewBox="0 0 520 260" role="img" aria-label="Illustration of a yellow car">
        <circle cx="390" cy="80" r="62" fill="#1c3557"/>
        <path d="M30 190v-45q5-22 40-28l60-8q45-52 105-54h80q55 5 100 58l55 14q25 8 25 30v33z" fill="#ffc93c"/>
        <path d="M155 110q35-35 78-36h30v38zM280 74h32q38 5 70 40l-102-1z" fill="#cfe3ff"/>
        <g fill="#0a1729" stroke="#c3d0e3" stroke-width="10"><circle cx="130" cy="192" r="36"/><circle cx="395" cy="192" r="36"/></g>
        <path d="M0 238h520" stroke="#c3d0e3" stroke-width="3"/>
      </svg>
    </div>
  </div>
  <div class="road"></div>
</header>

<main class="wrap" id="estimate">
  <form method="post" action="/#estimate">
    <h2>Car details</h2>
    {% for name, (label, lo, hi, example) in fields.items() %}
    <label>{{ label.replace(' code','') if choices.get(name) else label }}
      {% set value = form.get(name, example|string) %}
      {% if choices.get(name) %}
      <select name="{{ name }}">
        {% for text, code in choices[name].items() %}
        <option value="{{ code }}" {{ 'selected' if value == code|string }}>{{ text }}</option>
        {% endfor %}
      </select>
      {% else %}
      <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="any" value="{{ value }}" required>
      {% endif %}
    </label>
    {% endfor %}
    <button class="btn full">Estimate price</button>
  </form>

  <aside aria-live="polite">
    <h2>Estimated price</h2>
    {% if price is not none %}
      <div class="price">₹{{ "{:,.0f}".format(price) }}</div>
      <p>This is a statistical estimate. Condition, location and demand can change the real price.</p>
    {% elif error %}
      <p>{{ error }}</p>
    {% else %}
      <p>Fill in the car details and select Estimate price. Your result appears here.</p>
    {% endif %}
  </aside>
</main>

<section class="wrap tiles">
  <div><svg viewBox="0 0 48 48"><path d="M8 8h32v32H8zM15 18h18M15 26h18M15 33h9"/></svg><h3>Enter details</h3><p>Keep your registration papers handy for engine and power figures.</p></div>
  <div><svg viewBox="0 0 48 48"><path d="M6 36a18 18 0 0 1 36 0M24 36l10-12"/></svg><h3>Get an estimate</h3><p>The model weighs ten features, from year to transmission.</p></div>
  <div><svg viewBox="0 0 48 48"><path d="M24 5l16 6v12q-2 14-16 20Q10 37 8 23V11zM16 24l6 6 11-12"/></svg><h3>Compare first</h3><p>Check similar listings before you agree on a price.</p></div>
</section>
<footer>CarWorth. Estimates are for guidance only.</footer>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    price, error = None, None
    if request.method == "POST":
        try:
            row = {}
            for name, (label, lo, hi, _) in FIELDS.items():
                value = float(request.form[name])
                if not lo <= value <= hi:
                    raise ValueError(f"{label} must be between {lo} and {hi}.")
                row[name] = value
            result = model.predict(pd.DataFrame([row])[list(model.feature_names_in_)])[0]
            if result > 0:
                price = result
            else:
                error = "The model can't price this combination. Check the values and try again."
        except (KeyError, ValueError) as e:
            error = f"Check your input: {e}"
    return render_template_string(PAGE, fields=FIELDS, choices=CHOICES,
                                  form=request.form, price=price, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))