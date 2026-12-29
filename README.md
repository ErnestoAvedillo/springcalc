# springcalc

A Python library for **spring calculations**: compression, extension, and
torsion springs, including variable-geometry (conical, barrel...) compression
springs, and assemblies of compression springs in series, in parallel or
opposing each other. Includes material data, wire characteristic calculations, fatigue
analysis via the Goodman diagram, inverse design (geometry from a target rate
or force curve), PDF reports/spec sheets, and geometry export (JSON, CSV,
STEP).

Number of downloads: [![PyPI Downloads](https://img.shields.io/pypi/dm/springcalc)](https://pypi.org/project/springcalc/)

Want to help? Contact me at eacarretero@gmail.com

Visit the library on my github https://github.com/ErnestoAvedillo/springcalc  and clone the repository using:

    git clone git@github.com:ErnestoAvedillo/springcalc.git

## Structure

```
src/springcalc/         Library package
├── lineal/             Calculation engine (compression, extension, torsion, Goodman,
│                       3D visualization, progressive-compression animation)
├── assembly/           Compression springs working together (series, parallel, opposing)
├── pymodels/           Data models (pydantic): material, units, wire, positions
├── material/           Material and tolerance tables (CSV, package data)
├── regresiones/        Fitted models loaded at runtime
│   └── factor_f/       Shigley's factor f (plain JSON coefficients + loader)
├── plots/              Goodman diagram generation
├── report/             PDF reports (spring, assembly) and supplier spec sheet, geometry export
│                       (JSON/CSV/STEP)
├── inverse_calc/       Inverse design: find spring geometry from a target rate or curve,
│                       fit an assembly to a curve
└── persistence.py      Save/load spring models as portable JSON

tests/                  Tests (pytest)
scripts/regresiones/    Training scripts that regenerate the JSON coefficients (not runtime)
docs/                   Reference material (spreadsheet, papers explaining the
                        compression and inverse-design calculations)
```

## Installation

I recommend to use uv to install the library (https://docs.astral.sh/uv/):

```bash
# create the environment and install dependencies
uv init
uv add springcalc
```

STEP export needs the optional `step` extra, which pulls in `cadquery`
(a large OpenCASCADE dependency the rest of the library doesn't need):

```bash
uv add "springcalc[step]"      # or: pip install "springcalc[step]"
```

## Usage

```python
from springcalc import Material, CompressionSpring

material = Material(material_name="SH")
spring = CompressionSpring(material=material, wire_diameter=1.0)
spring.set_geometry(outer_diameter=10.0, free_length=50.0, nr_coils=10)
properties = spring.get_spring_data()
for key, value in properties.items():
    print(f"{key}: {value}")
```

Generating a PDF report (spring data, load/travel/diameter curves, and the
Goodman fatigue diagram):

```python
from springcalc.report import SpringPDFReport

report = SpringPDFReport(spring, title="Spring XYZ-123")
report.build("spring_report.pdf")
```

Two springs working in parallel, and a report of the whole assembly:

```python
from springcalc import AssemblyPDFReport, ParallelSprings

inner = CompressionSpring(material=material, wire_diameter=0.8)
inner.set_geometry(outer_diameter=7.0, free_length=45.0, nr_coils=10)

assembly = ParallelSprings(springs=[spring, inner])
force, lengths = assembly.current_system_force(35)   # total force with both at 35 mm
print(force, assembly.spring_forces(35))             # and the share of each spring

AssemblyPDFReport(assembly, positions=[45, 40, 35], names=["Outer", "Inner"]).build("assembly_report.pdf")
```

## API Reference

- [Material data](#material-data) — `Material`, `get_available_materials()`
- [Wire characteristics](#wire-characteristics) — `WireCharacteristics`
- [Compression springs](#compression-springs) — `CompressionSpring`
- [Extension springs](#extension-springs) — `ExtensionSpring`
- [Torsion springs](#torsion-springs) — `TorsionSpring`
- [Spring assemblies](#spring-assemblies) — `SeriesSprings`, `ParallelSprings`, `OpposingSprings`
- [Fatigue analysis (Goodman diagram)](#fatigue-analysis-goodman-diagram) — `GoodmanData`, `GoodmanAnalyzer`, `Goodman`, `generate_goodman_diagram()`
- [Position tables](#position-tables) — `LinearPositionsTable`, `AngularPositionsTable`
- [PDF reports](#pdf-reports) — `SpringPDFReport`, `AssemblyPDFReport`, `SupplierSpecSheet`
- [Geometry export](#geometry-export) — `spring_geometry_to_dict()`, `spring_geometry_to_json()`, `spring_geometry_to_csv()`, `spring_geometry_profile()`, `spring_geometry_to_step()`, `spring_centerline_points()`
- [Saving and loading models](#saving-and-loading-models) — `save_model()`, `load_model()`, `export_model()`, `import_model()`, `model_to_json()`, `model_from_json()`
- [Advanced: variable-geometry springs](#advanced-variable-geometry-springs) — `VariableLinealSpring`, `CompressionSpringGeneral`
- [Animating progressive compression](#animating-progressive-compression) — `CompressionAnimator`
- [Inverse design](#inverse-design) — `CompressionSpringInverseDesigner`, `ConicalCompressionSpringInverseDesigner`, `ConicalCurveCompressionSpringInverseDesigner`, `GeneralCompressionSpringInverseDesigner`, `fit_assembly_to_curve()`
- [Other helpers](#other-helpers) — `get_materials_dataframe()`, `get_wire_tolerance()`, `get_RMa_range()`, `COMPRESSION_SPRING_END_TYPES`, `interactive_backend()`

All physical quantities are [`pint`](https://pint.readthedocs.io/) `Quantity`
objects (a number with a unit, e.g. `20.0 millimeter`). Plain numbers passed
into a field are usually interpreted in that field's default unit (mm, N,
degrees...), but a few methods require an explicit `Quantity` — those are
called out below. Import the shared unit registry with:

```python
from springcalc.pymodels.units import ureg

length = 20 * ureg.mm
angle = 90 * ureg.degree
```

### Material data

`Material` (`springcalc.pymodels.material.Material`) is a pydantic model that
looks up a named material's mechanical properties from `material/materials.csv`
and auto-fills any field you don't pass explicitly.

| Member | Description |
|---|---|
| `Material(material_name, young_modulus=None, shear_modulus=None, elastic_limit_factor=None, poisson_coef=None, RMa_file=None)` | Construct a material by name; unset fields are auto-filled from `materials.csv`. |
| `.young_modulus` | Young's modulus E, as a `Quantity` in MPa. |
| `.shear_modulus` | Shear modulus G, as a `Quantity` in MPa. |
| `.elastic_limit_factor` | Dimensionless factor used to derive the fatigue limit. |
| `.poisson_coef` | Poisson's ratio (dimensionless). |
| `.RMa_file` | Name of the CSV (in `material/`) with tensile-strength ranges by wire diameter. |
| `get_available_materials()` | Module-level function: list of valid `material_name` values. |
| `Material.list_available_materials()` | Classmethod: list of valid `material_name` values (same as `get_available_materials()`). |
| `Material.material_exists(material_name)` | Classmethod: whether a material is already registered. |
| `Material.create_material(material_name, young_modulus, shear_modulus, elastic_limit_factor, poisson_coef, description="", RMa_file=None, RMa_data=None, overwrite=False)` | Classmethod: register a new material in `materials.csv` (and optionally its `RMa_file` table) and return it. Raises `ValueError` if the name already exists, unless `overwrite=True`. |

```python
from springcalc import Material, get_available_materials

print(get_available_materials())
# ['SL', 'SM', 'DM', 'SH', 'DH', 'TDC', 'TDCrV', ...]

material = Material(material_name="SH")
print(material.young_modulus)    # 206000.0 megapascal
print(material.shear_modulus)    # 81500.0 megapascal
print(material.poisson_coef)     # 0.3 dimensionless
```

Adding a new material — `young_modulus`/`shear_modulus` accept a unit string, a
plain number (assumed MPa), or a `Quantity`; `elastic_limit_factor` and
`poisson_coef` are dimensionless. Once created, the material is loadable by
name like any built-in one:

```python
from springcalc import Material

custom = Material.create_material(
    material_name="CustomSteel",
    young_modulus="210000 MPa",
    shear_modulus=81000,
    elastic_limit_factor=0.5,
    poisson_coef=0.3,
    description="Custom steel for a special order",
    RMa_data=[(1.0, 1600, 1800), (2.0, 1500, 1700)],  # (diameter mm, RMa_min, RMa_max)
)

# From now on it behaves like any other material
same_material = Material(material_name="CustomSteel")
```

### Wire characteristics

`WireCharacteristics` (`springcalc.pymodels.wire_characteristics.WireCharacteristics`)
is the base class of every spring type. Given a material and a wire diameter,
it looks up the wire diameter tolerance and the tensile-strength range (RMa)
for that diameter.

| Member | Description |
|---|---|
| `WireCharacteristics(material, wire_diameter)` | `wire_diameter` may be a plain number (interpreted in mm) or a `Quantity`. |
| `.diameter_tolerance` | Manufacturing tolerance for this diameter (from `DIAMETRO_TOLERANCIAS.csv`). |
| `.RMa_min` / `.RMa_max` | Tensile-strength range for this material and diameter, from `material.RMa_file`. |
| `.set_material(material, wire_diameter)` | Re-assign the material/diameter and refresh the derived fields. |

```python
from springcalc import Material
from springcalc.pymodels.wire_characteristics import WireCharacteristics

material = Material(material_name="SH")
wire = WireCharacteristics(material=material, wire_diameter=2.0)
print(wire.diameter_tolerance)          # 0.025
print(wire.RMa_min, wire.RMa_max)       # 1980.0 2200.0
```

### Compression springs

`CompressionSpring` (`springcalc.lineal.compresion.CompressionSpring`, also
exported as `springcalc.CompressionSpring`) is the main entry point for
helical compression springs. It extends `LinealSpring`
(`springcalc.lineal.lineal.LinealSpring`), the shared calculation engine also
used by `ExtensionSpring`.

| Method | Description |
|---|---|
| `CompressionSpring(material, wire_diameter, **data)` | Create the spring. |
| `.set_geometry(mean_diameter=None, outer_diameter=None, inner_diameter=None, nr_coils=None, pitch=None, free_length=None, type_of_end=None)` | Set the full geometry in one call: exactly one diameter and exactly two of `nr_coils`/`pitch`/`free_length`. `type_of_end` (one of `constants.COMPRESSION_SPRING_END_TYPES`, e.g. `"open_ground"`) is optional and, if given, overrides the spring's default before the active-coil count is computed. Equivalent to calling `.set_diameter()` followed by `.calculate_spring_properties()`. Returns `.get_spring_data()`. |
| `.set_diameter(mean_diameter=None, outer_diameter=None, inner_diameter=None)` | Set exactly one of the three diameters; derives the others and the spring index/Wahl factor. |
| `.calculate_spring_properties(nr_coils=None, pitch=None, free_length=None)` | Provide exactly two of the three; computes coils, active coils, Wahl factor, spring constant, solid length, and wire length. |
| `.add_load_position(length)` | Record the load/stress/outer-diameter at a given compressed length, for the load-position table and fatigue analysis. |
| `.empty_tables()` | Clear the recorded load positions. |
| `.get_spring_data()` | `dict` with all computed spring properties (material, diameters, constants, Wahl factor, etc.). |
| `.get_data_positions()` / `.get_data_travels()` | List of `LinearLoadPosition` recorded via `add_load_position`. |
| `.get_forces_vs_position_graph(show=False)` | Load vs. absolute position curve; returns a base64-encoded PNG. |
| `.get_forces_vs_travel_graph(show=False)` | Load vs. travel (compression from free length) curve; returns a base64 PNG. |
| `.get_diameter_graph(show=False)` | Outer diameter vs. position curve; returns a base64 PNG. |
| `.get_diameter_vs_position_graph(show=False)` | Outer diameter curve plus a to-scale cross-section diagram; returns a base64 PNG. |
| `.get_3d_plot(num_points=200, show=False, isometric=True)` | Renders the coiled wire geometry in 3D (constant mean diameter and pitch); returns a base64 PNG. Defaults to an orthographic isometric view, matching how spring drawings are conventionally presented. |
| `.create_goodman_diagram(show=False)` | Runs the fatigue (Goodman) analysis from the recorded positions; returns `{"image", "analysis", "stresses"}` or `{"error", "traceback"}`. |
| `.get_stress_max()` / `.get_stress_min()` | Max/min stress across recorded positions (raises if none are recorded). |
| `.get_load_max()` / `.get_load_min()` | Max/min load across recorded positions. |
| `.calculate_solid_length()` | Coils-stacked solid (fully compressed) length. |
| `.calculate_wire_length()` | Total wire length needed to wind the spring. |
| `.set_number_cycles(number_cycles)` | Design life, in cycles, used by the fatigue analysis (default 1e6). |

```python
from springcalc import Material, CompressionSpring

material = Material(material_name="SL")
spring = CompressionSpring(material=material, wire_diameter=2.5)
spring.set_geometry(outer_diameter=30, pitch=20, free_length=100)  # mm

# Equivalent to calling separately:
#   spring.set_diameter(outer_diameter=30)
#   spring.calculate_spring_properties(pitch=20, free_length=100)

for length_mm in [30, 40, 50, 60, 70, 80, 90, 100]:
    spring.add_load_position(length=length_mm)

data = spring.get_spring_data()
print(data["spring_constant"])          # ~3.60 N / mm
print(data["wahl_factor_category"])     # 'green' -> C=11 is in a normal manufacturable range

# Graphs (base64 PNGs, ready to embed in HTML or a PDF)
load_vs_position_png = spring.get_forces_vs_position_graph()
diameter_png = spring.get_diameter_vs_position_graph()

# Fatigue analysis from the recorded positions
result = spring.create_goodman_diagram()
print(result["analysis"]["safety_factor"])
```

### Extension springs

`ExtensionSpring` (`springcalc.lineal.extension.ExtensionSpring`, also exported
as `springcalc.ExtensionSpring`) models helical extension springs. It extends
`LinealSpring` directly (not `CompressionSpring`).

| Method | Description |
|---|---|
| `ExtensionSpring(material, wire_diameter, **data)` | Create the spring. |
| `.set_geometry(mean_diameter=None, outer_diameter=None, inner_diameter=None, nr_coils=None, pitch=None, free_length=None, type_of_end=None)` | One-call setup: exactly one diameter and **all three** of `nr_coils`/`pitch`/`free_length` (raises otherwise). Equivalent to `.set_diameter()` followed by `.calculate_spring_properties()`. Returns `.get_spring_data()`. |
| `.set_diameter(mean_diameter=None, outer_diameter=None, inner_diameter=None)` | Set exactly one diameter (plain number in mm or a `Quantity`). |
| `.calculate_spring_properties(nr_coils=None, pitch=None, free_length=None)` | Pass `nr_coils` (required); `pitch` is optional and defaults to the wire diameter (close-wound). `free_length` is the unloaded length between hooks (coil body plus hooks); it defaults to the body length `nr_coils × pitch` and can't be shorter than it (raises `ValueError`). Travel and load are measured from `free_length`. Computes active coils, spring constant, and wire length. |
| `.add_load_position(length)` | Record the load/stress/outer-diameter at a given extended length (must be ≥ free length). Pass a plain number in mm, not a `Quantity`. |
| `.calculate_positions_table(step: list)` | Convenience: call `add_load_position` for each length in `step`. |
| `.empty_tables()` | Clear the recorded load positions. |
| `.get_spring_data()` | `dict` with all computed spring properties. |
| `.get_data_positions()` / `.get_data_travels()` | List of recorded `LinearLoadPosition`. |
| `.get_forces_vs_position_graph(show=False)` / `.get_forces_vs_travel_graph(show=False)` | Load curves; return base64 PNGs. |
| `.get_diameter_graph(show=False)` / `.get_diameter_vs_position_graph(show=False)` | Diameter curves; return base64 PNGs. |
| `.create_goodman_diagram(show=False)` | Fatigue analysis from the recorded positions; returns `{"image", "analysis", "stresses"}` or `{"error", "traceback"}`. |
| `.get_stress_max()` / `.get_stress_min()` / `.get_load_max()` / `.get_load_min()` | Extremes across recorded positions. |
| `.set_number_cycles(number_cycles)` | Design life in cycles for the fatigue analysis. |
| `.set_initial_stress(initial_stress)` | Set the spring's initial tension (pre-load) stress. |

```python
from springcalc import Material, ExtensionSpring
from springcalc.pymodels.units import ureg

material = Material(material_name="SH")
spring = ExtensionSpring(material=material, wire_diameter=1.5)
spring.set_diameter(outer_diameter=15 * ureg.mm)   # a plain 15 (mm) works too
spring.calculate_spring_properties(nr_coils=10)    # pitch defaults to the wire diameter -> free_length = 10 * 1.5 = 15 mm

spring.calculate_positions_table([20, 25, 30, 35])  # extend beyond the 15 mm free length

data = spring.get_spring_data()
print(data["spring_constant"])   # ~2.33 N / mm

result = spring.create_goodman_diagram()
print(result["analysis"]["safety_factor"])
```

### Torsion springs

`TorsionSpring` (`springcalc.lineal.torsion.TorsionSpring`, also exported as
`springcalc.TorsionSpring`) models helical torsion springs, tracking angular
position/travel and torque instead of linear load. It extends
`WireCharacteristics` directly. Its fatigue check treats the wire as loaded in
bending (`load_type="flexion"`).

| Method | Description |
|---|---|
| `TorsionSpring(material, wire_diameter, **data)` | Create the spring. |
| `.set_geometry(mean_diameter=None, outer_diameter=None, inner_diameter=None, nr_coils=None, pitch=None, free_angle=None, fixed_leg_radius=None, mobile_leg_radius=None)` | One-call setup: pass exactly one of the three diameters plus `nr_coils`/`pitch`/`free_angle`/`fixed_leg_radius`/`mobile_leg_radius`. Sets geometry and computes every derived property. Returns `.get_spring_properties()`. |
| `.calculate_spring_properties()` | Re-run the derived-property calculations after changing an input. |
| `.add_position(angle_travel=None, torque=None)` | Record a working position from either an angular travel or a torque (exactly one). |
| `.add_load_position(length)` | Alias for `.add_position(angle_travel=length)`, mirroring the linear springs' API. |
| `.clean_positions()` | Clear the recorded positions. |
| `.get_positions()` / `.get_data_positions()` / `.get_data_travels()` | List of recorded `AngularLoadPosition`. |
| `.get_spring_properties()` / `.get_spring_data()` | `dict` with all computed properties (diameters, angles, leg lengths, spring constant, Wahl factor, etc.). |
| `.calculate_torque(rotation_angle)` | Torque required for a given rotation angle. |
| `.calculate_stress(torque)` | Max wire stress for a given torque. |
| `.get_stress_max()` / `.get_stress_min()` / `.get_load_max()` / `.get_load_min()` | Extremes across recorded positions. |
| `.get_forces_vs_position_graph(show=False)` / `.get_forces_vs_travel_graph(show=False)` | Torque vs. angular position/travel curves; return base64 PNGs. |
| `.get_diameter_vs_position_graph(show=False)` | Outer diameter curve plus a cross-section diagram; returns a base64 PNG. |
| `.get_3d_plot(num_points=200, show=False, isometric=True)` | 3D render of the coils; returns a base64 PNG. |
| `.create_goodman_diagram(show=False)` | Fatigue (Goodman, bending) analysis from the recorded positions; returns `{"image", "analysis", "stresses"}` or `{"error", "traceback"}`. |
| `.set_number_cycles(number_cycles)` / `.set_shot_peening(shot_peening)` | Fatigue inputs used by `.create_goodman_diagram()`. |

```python
from springcalc import Material, TorsionSpring
from springcalc.pymodels.units import ureg

material = Material(material_name="SH")
spring = TorsionSpring(material=material, wire_diameter=1.0)
spring.set_geometry(
    mean_diameter=10 * ureg.mm,
    nr_coils=8,
    pitch=1.2 * ureg.mm,
    free_angle=180 * ureg.degree,
    fixed_leg_radius=15 * ureg.mm,
    mobile_leg_radius=15 * ureg.mm,
)
print(spring.spring_constant)   # ~35 mm*N/rad

spring.add_position(angle_travel=30 * ureg.degree)
for position in spring.get_positions():
    print(position)

result = spring.create_goodman_diagram()
print(result["analysis"]["safety_factor"])
```

### Spring assemblies

`springcalc.assembly` calculates several compression springs working together
as if they were a single one: the force at a length, the length under a force,
the share of the load each spring carries, and its fatigue safety factor. All
the classes are also exported from `springcalc`.

| Class | What it represents |
|---|---|
| `SeriesSprings` | Springs stacked one on another. They all carry the **same force** and their deflections add up, so the assembly is softer than any of them: 1/k = Σ 1/kᵢ. |
| `ParallelSprings` | Springs side by side (or concentric) on the same base. They all share the **same length** and their forces add up, so the assembly is stiffer: k = Σ kᵢ. |
| `OpposingSprings` | A part held between two springs that push against each other in a fixed space. Their **forces subtract**, but their constants still add up. |

The formulas for k only hold while every spring is working. The classes also
follow what happens outside that range, which is why the load curve of an
assembly is made of straight segments:

- in **series**, a spring that becomes solid stops deflecting and the assembly
  gets stiffer;
- in **parallel**, a spring shorter than the others carries no load until the
  plate reaches it;
- in **opposing** springs, a spring that reaches its free length loses contact
  with the part.

The three classes accept both `CompressionSpring` and
`CompressionSpringGeneral` (conical, variable pitch...), mixed as needed. For
the second one:

- call `calculate_spring_properties()` before adding it;
- its real load curve is used, which gets stiffer as the coils touch, so
  `.spring_constant` is only valid at the start of the travel;
- with an `initial_force`, it doesn't move until the force exceeds that preload;
- `fit_assembly_to_curve` doesn't adjust it, and raises `ValueError`.

Lengths, positions and forces can be plain numbers (mm, N) or `Quantity`
values, and results are always `Quantity`. The examples below use these three
springs:

```python
from springcalc import CompressionSpring, Material


def make_spring(wire_diameter, outer_diameter, free_length):
    spring = CompressionSpring(Material(material_name="SL"), wire_diameter)
    spring.set_geometry(outer_diameter=outer_diameter, nr_coils=8, free_length=free_length)
    return spring


a = make_spring(2.5, 30, 100)   # 2.94 N/mm, solid at 20 mm
b = make_spring(2.0, 20, 80)    # 4.30 N/mm, solid at 16 mm
c = make_spring(3.0, 30, 100)   # 6.45 N/mm, solid at 24 mm
```

With a conical spring:

```python
from springcalc import CompressionSpringGeneral, ParallelSprings, ureg

cone = CompressionSpringGeneral(Material(material_name="SL"), 3)
cone.set_geometry(f_mean_diameter=lambda h: 40 * ureg.mm - 0.25 * h,   # 40 to 20 mm
                  f_pitch=lambda h: 10 * ureg.mm, free_length=80 * ureg.mm)
cone.calculate_spring_properties()
mixed = ParallelSprings(springs=[a, cone])
```

#### `SpringAssembly`, `SeriesSprings` and `ParallelSprings`

`SpringAssembly` (`springcalc.assembly.spring_assembly`) is the abstract base
class with everything series and parallel have in common; use it for type
checks, not to create objects. `SeriesSprings` and `ParallelSprings` have the
same members:

| Member | Description |
|---|---|
| `SeriesSprings(springs, required_safety_factor=None)` / `ParallelSprings(springs, required_safety_factor=None)` | `springs` is a list with at least one `CompressionSpring` or `CompressionSpringGeneral` (with its geometry already set) or another `SeriesSprings`/`ParallelSprings`. `required_safety_factor` is a design requirement for [`fit_assembly_to_curve`](#fitting-an-assembly-to-a-force-displacement-curve); it doesn't affect any other calculation. |
| `.spring_constant` | Equivalent constant while every spring is working and none is solid. |
| `.free_length` | Length without load: the sum in series, the longest spring in parallel. |
| `.solid_length` | Minimum length: the sum in series; in parallel, the largest one, since the first spring to become solid stops the rest. |
| `.current_system_force(current_length)` | `(force, lengths)` at a total length, where `lengths` has the length of each member. Raises `ValueError` outside solid–free length. |
| `.current_spring_length(force)` | The inverse: `(total_length, lengths)` under a force. Above the force that makes the assembly solid, it stays at the solid length. |
| `.safety_factors(length1, length2)` | Fatigue safety factor (Goodman) of every single spring when the assembly works between two lengths. `inf` for a spring without load. |
| `.add(spring)` | Add a spring or an assembly. Raises `ValueError` if the assembly would contain itself. |
| `.remove(spring)` | Remove a direct member. Pass the same object that was added: an identical spring is not enough. The last one can't be removed. |
| `.spring_forces(current_length)` | **`ParallelSprings` only**: force of each member at a length. (In series, it is the same for all.) |

```python
from springcalc import SeriesSprings, ParallelSprings

series = SeriesSprings(springs=[a, b])
print(series.spring_constant, series.free_length)       # ~1.75 N/mm, 180 mm

parallel = ParallelSprings(springs=[a, b])
print(parallel.spring_constant, parallel.free_length)   # ~7.24 N/mm, 100 mm

force, lengths = parallel.current_system_force(60)
print(force)                                # ~203.8 N
print(parallel.spring_forces(60))           # ~117.8 N in a, ~86.0 N in b
print(parallel.current_system_force(90))    # ~29.4 N: b (80 mm) is not touched yet

total_length, lengths = series.current_spring_length(100)
print(total_length, lengths)                # ~122.8 mm: ~66.0 mm in a, ~56.7 mm in b

print(parallel.safety_factors(100, 60))     # one factor per spring

parallel.add(c)
parallel.remove(c)
```

Assemblies can be **nested** to any depth. `lengths` has one value per direct
member, so ask the inner assembly to see how it shares its load:

```python
pair = ParallelSprings(springs=[a, b])
system = SeriesSprings(springs=[pair, c])    # a and b in parallel, on top of c

force, lengths = system.current_system_force(130)
print(force)                                 # ~198.3 N
print(lengths)                               # ~60.7 mm in the pair, ~69.3 mm in c
print(pair.spring_forces(lengths[0]))        # ~115.5 N in a, ~82.8 N in b
```

An assembly holds references to its members, not copies: changing `pair`
afterwards also changes `system`.

#### `OpposingSprings`

`OpposingSprings` (`springcalc.assembly.opposing_spring`) describes a part
between two springs, such as a centred spool valve:

```
|--- left --->[part]<--- right ---|
|<--------- total_length -------->|
```

A **position** is the distance from the left wall to the part, and forces on
the part are positive towards the right.

| Member | Description |
|---|---|
| `OpposingSprings(left, right, total_length, part_thickness=0 mm, required_safety_factor=None)` | Each side is a `CompressionSpring`, a `CompressionSpringGeneral`, a `SeriesSprings` or a `ParallelSprings`. Raises `ValueError` if the springs don't fit in the space even when solid, or if they would be loose. |
| `.equilibrium_position` | Where the part rests without external force. |
| `.equilibrium_force` | Force of each spring at that position (the preload). |
| `.spring_constant` | Constant around the equilibrium while every spring is working: the sum of both sides. |
| `.available_length` | Space shared by both springs: `total_length - part_thickness`. |
| `.position_range` | `(min, max)` positions, where the left and the right spring become solid. |
| `.net_force(position)` | Force of both springs on the part. |
| `.spring_forces(position)` / `.spring_lengths(position)` | `(left, right)` forces (both positive) and lengths. |
| `.position_at_force(external_force)` | Where the part rests under an external force. If it is too high, returns the end of `position_range`. |
| `.safety_factors(position1, position2)` | Fatigue safety factor of every single spring, left side first, when the part moves between two positions. |

```python
from springcalc import OpposingSprings

valve = OpposingSprings(left=a, right=b, total_length=140, part_thickness=10)
print(valve.equilibrium_position, valve.equilibrium_force)   # ~70.3 mm, ~87.4 N
print(valve.net_force(60))                                   # ~74.8 N, towards the right
print(valve.position_at_force(50))                           # ~77.2 mm
print(valve.position_range)                                  # 20 mm to 114 mm
```

An `OpposingSprings` can't be a member of another assembly.

**What assemblies don't check:** buckling, whether concentric springs fit one
inside another, and the impact or wear between coils when a spring becomes
solid. They can't be saved with `save_model` either; save each spring instead.

### Fatigue analysis (Goodman diagram)

`springcalc.lineal.goodman` implements the fatigue check of spring wire in
torsion, axial, or flexural loading. The strength comes from:

1. **DIN EN 13906** (parts 1:2002 and 3:2001), when it has a diagram for the
   material, load and shot peening: DH, SH (shot peened only), the TD and VD
   grades, X10CrNi18-8 and X7CrNiAl17-7. The curves are in
   `material/DIN_fatigue_curves.csv`, read from the printed diagrams (about
   ±10 MPa).
2. **Shigley** (9th ed., modified Goodman) otherwise, including the materials
   you register.

`summary["method"]` and `summary["source"]` tell which one was used, and
`summary["warnings"]` what to be careful with. Some limits of the curves:

- Lives below the shortest diagram use that diagram. For DH without shot
  peening the only one is for 10⁷ cycles, so shorter lives are on the safe side.
- For wires thicker, or lives longer, than the diagrams, the lower of the DIN
  and Shigley strengths is used.
- DIN EN 13906-2 gives no fatigue strength for extension springs. Their factor
  is only the one of the coils, not of the hooks.
- Conical and other variable springs are checked at their largest coil.

The `create_goodman_diagram()` method of every spring class
(`CompressionSpring`, `ExtensionSpring`, `TorsionSpring`,
`CompressionSpringGeneral`) uses this internally, but it can also be used
directly.

| Member | Description |
|---|---|
| `GoodmanData(material, wire_diameter, load_type="axial", number_cycles=1e6)` | Pydantic input model. `load_type` is `"axial"`, `"torsion"`, or `"flexion"`. |
| `GoodmanAnalyzer(data, shot_peening=False)` | Finds the fatigue strength: the DIN EN 13906 curve, or the Marin factors, endurance limit `Sse` and fatigue strength `Ssf` of Shigley. |
| `.calculate_safety_factor(sigma_max, sigma_min)` | Safety factor for an operating stress cycle: how much both stresses can grow in proportion. |
| `.get_analysis_summary(sigma_max, sigma_min)` | `dict` with the method and source, the limits used, Shigley's factors and strengths, the operating point, the safety factor and the warnings. |
| `.plot_diagram(sigma_max, sigma_min, show_plot=True)` | Returns a matplotlib `Figure` with the Goodman envelope (upper against lower stress, as in DIN EN 13906) and the operating point. |
| `.get_diagram_image(sigma_max, sigma_min)` | Same diagram, returned as a base64 PNG string. |
| `Goodman(material, wire_diameter, load_type="axial", number_cycles=1e6, shot_peening=False)` | Backwards-compatible wrapper around `GoodmanAnalyzer` with the same methods (`plot_goodman_graph`, `get_goodman_graph`, etc.). |
| `generate_goodman_diagram(spring, initial_length, final_length, shot_peening=False, number_cycles=1e6)` | Module function in `springcalc.plots`: derives max/min load and stress for a spring compressed between two lengths, and returns the same `{"image", "analysis", "stresses"}` dict. **`initial_length`/`final_length` must be `Quantity` values** (they're subtracted directly from `spring.free_length`). |

```python
from springcalc import Material, GoodmanData, GoodmanAnalyzer

material = Material(material_name="DH")
data = GoodmanData(material=material, wire_diameter=1.0, load_type="torsion", number_cycles=1e5)
analyzer = GoodmanAnalyzer(data)

sigma_max, sigma_min = 400, 100   # MPa
print(analyzer.calculate_safety_factor(sigma_max, sigma_min))
summary = analyzer.get_analysis_summary(sigma_max, sigma_min)
print(summary["source"], summary["limits"]["upper_at_zero_MPa"], summary["limits"]["upper_max_MPa"])
```

Using the standalone helper directly on a `CompressionSpring` instance (see
the [Compression springs](#compression-springs) example for how `spring` was
built), instead of calling `spring.create_goodman_diagram()`:

```python
from springcalc.plots import generate_goodman_diagram
from springcalc.pymodels.units import ureg

result = generate_goodman_diagram(spring, initial_length=100 * ureg.mm, final_length=40 * ureg.mm)
print(result["analysis"]["safety_factor"])
```

### Position tables

Every spring stores its recorded working positions in a pydantic list model
under `.positions`, populated via each spring's `add_load_position`/
`add_position` method rather than built by hand — but they're documented here
since `.get_data_positions()` returns their contents.

| Model | Used by | Fields |
|---|---|---|
| `LinearLoadPosition` (`springcalc.pymodels.positions`) | `CompressionSpring`, `ExtensionSpring` | `.position`, `.travel`, `.load` (N), `.stress` (MPa), `.outer_diameter`, `.inner_diameter` — all `Quantity`. |
| `LinearPositionsTable` | same | `.positions`: `list[LinearLoadPosition]`. `.add_load_position(...)`, `.clear_table()`. |
| `AngularLoadPosition` | `TorsionSpring` | Same fields as above, with `.position`/`.travel` in degrees and `.load` in N·mm (torque). |
| `AngularPositionsTable` | `TorsionSpring` | `.positions`: `list[AngularLoadPosition]`. `.add_load_position(...)`, `.clear_table()`. |

```python
# `spring` is any CompressionSpring/ExtensionSpring/TorsionSpring instance
# with load positions already recorded via add_load_position/add_position.
for position in spring.get_data_positions():
    print(position.position, position.load, position.stress)
```

### PDF reports

`SpringPDFReport` (`springcalc.report.SpringPDFReport`, also exported as
`springcalc.SpringPDFReport`) renders a spring's data, a 3D isometric view,
curves, and the Goodman diagram into a printable PDF using `reportlab`.

| Method | Description |
|---|---|
| `SpringPDFReport(spring, title=None)` | Wrap a `CompressionSpring` or `CompressionSpringGeneral` (with load positions already added via `add_load_position`, for the fullest report). `spring` may also be an inverse-design result that carries the spring as `.spring` (e.g. `ConicalCurveInverseDesign`). |
| `.build(output_path)` | Render the report and write it to `output_path`. Returns the path. Includes the spring data table, a 3D isometric view (from `spring.get_3d_plot()`), the load/geometry curves, the load-position table, and the Goodman diagram. Degrades gracefully (with a placeholder message) if a graph or the Goodman analysis can't be generated, e.g. no load positions recorded yet. |

When the wrapped object is a curve-fit inverse-design result (one with
`target_displacement`/`target_load`), the load graphs show the required loads
as red points, and the report adds a *Required vs. calculated load* table
listing each target point, the load the spring actually delivers there, the
deviation (N and %), and the overall RMS deviation.

```python
from springcalc.report import SpringPDFReport

# `spring` is a CompressionSpring instance (see the Compression springs example)
report = SpringPDFReport(spring, title="Spring XYZ-123")
report.build("spring_report.pdf")

# ...or straight from an inverse-design result (see Inverse design below)
SpringPDFReport(result, title="Fitted spring").build("fitted_report.pdf")
```

`AssemblyPDFReport` (`springcalc.report.AssemblyPDFReport`, also exported as
`springcalc.AssemblyPDFReport`) does the same for a whole
[assembly](#spring-assemblies). It starts with the assembly: a sketch of the
arrangement, its data, the springs side by side with their safety factors,
notes on what to look at (springs that become solid, carry no load or miss the
required factor), the load curves and how the load is shared. Then it includes
the complete `SpringPDFReport` of **every spring**, at the lengths it really has
inside the assembly. Your springs and their recorded positions are not modified.

| Method | Description |
|---|---|
| `AssemblyPDFReport(assembly, title=None, positions=None, names=None)` | `assembly` is a `SeriesSprings`, `ParallelSprings` or `OpposingSprings`, or an `AssemblyCurveFit`, which adds the required curve to the graph and the *Required vs. calculated load* table. `positions` are the working points in mm (total lengths, or part positions for `OpposingSprings`), at least two; the loads and safety factors are those between the first and the last. By default, the range of the fitted curve or, without one, the whole travel until solid. `names` are the names of the springs, in order. |
| `.build(output_path)` | Write the PDF to `output_path`; returns the path. |

```python
from springcalc import AssemblyPDFReport

# `system` and `fit` come from the assembly examples
AssemblyPDFReport(system, title="Valve springs", positions=[190, 170, 150, 130],
                  names=["Outer", "Inner", "Base"]).build("assembly_report.pdf")
AssemblyPDFReport(fit, title="Fitted assembly").build("fitted_assembly_report.pdf")
```

Set `positions` to the real working range: with the default one the springs are
compressed until solid, which gives the lowest possible safety factors.

`SupplierSpecSheet` (`springcalc.report.SupplierSpecSheet`, also exported as
`springcalc.SupplierSpecSheet`) produces a shorter manufacturing spec-sheet
PDF, meant to hand to a supplier for quoting/manufacturing: the spring data,
the diameter/pitch profile table for variable-geometry springs, a note on the
standard wire size, and a 3D view.

| Method | Description |
|---|---|
| `SupplierSpecSheet(design, title=None, part_number=None)` | Wrap a spring or an inverse-design result carrying one as `.spring`. |
| `.build(output_path)` | Write the PDF to `output_path`; returns the path. |

```python
from springcalc import SupplierSpecSheet

# `result` is an inverse-design result (see Inverse design); a plain spring works too
SupplierSpecSheet(result, title="Spring XYZ-123", part_number="XYZ-123").build("spring_spec.pdf")
```

### Geometry export

`springcalc.report.geometry_export` and `springcalc.report.step_export` (all
functions also exported from `springcalc`) hand a spring's geometry to other
tools. Each one takes a built spring or an inverse-design result carrying one
as `.spring`; extra fields of a design result (taper diameters/pitches,
safety-factor target, curve fit quality...) are included too.

| Function | Description |
|---|---|
| `spring_geometry_to_dict(design)` | JSON-safe `dict`: everything in `get_spring_data()` plus end type, forming, wire tolerance, RMa range, and (for variable-geometry springs) a sampled `geometry_profile`. `Quantity` values become `"<magnitude> <units>"` strings. |
| `spring_geometry_to_json(design, indent=2)` | The same dict, as a JSON string. |
| `spring_geometry_to_csv(design, output_path)` | Two-column `property,value` CSV, followed by a `position_mm,mean_diameter_mm,pitch_mm` profile table when there is one. Returns the path. |
| `spring_geometry_profile(spring, num_points=5)` | Samples `f_mean_diameter`/`f_pitch` at `num_points` positions from h=0 to `free_length`; `[]` for springs without a variable profile (e.g. `CompressionSpring`). |
| `spring_geometry_to_step(design, output_path, num_points=300, length=None, include_centerline=True, steps=100)` | STEP (ISO 10303) model of the coil wire, for checking fit/interference in a CAD assembly. Needs a `CompressionSpringGeneral` and the optional `step` extra (see [Installation](#installation)). `length` (a `Quantity` or a plain number in mm, between the solid and free length) exports the spring **compressed to that length** instead of free; the shape comes from `simulate_progressive_compression` (`steps` steps), so coils in contact stay closed. `include_centerline` adds the wire's centre line as a spline edge next to the solid. The solid is a compound of overlapping cylinders and spheres, fine as a visual/dimensional reference but **not** suitable for volume/centre-of-gravity queries or further boolean operations; ground ends are not modelled. |
| `spring_centerline_points(design, num_points=300, length=None, steps=100)` | The centre line used above, as an `(N, 3)` numpy array of x, y, z in mm (free, or compressed to `length`). Doesn't need cadquery. |

```python
from springcalc import spring_geometry_to_json, spring_geometry_to_csv, spring_geometry_to_step, ureg

# `result` is a conical/general inverse-design result, or a CompressionSpringGeneral
print(spring_geometry_to_json(result))
spring_geometry_to_csv(result, "spring_geometry.csv")
spring_geometry_to_step(result, "spring_free.step")   # requires springcalc[step]

# The same spring compressed to 40 mm (solid + centre-line spline)
spring_geometry_to_step(result, "spring_40mm.step", length=40 * ureg.mm)
```

### Saving and loading models

`springcalc.persistence` (all functions also exported from `springcalc`) saves
a live spring to a portable JSON file and rebuilds a fully working object of
the same type from it. Supported types: `CompressionSpring`,
`CompressionSpringGeneral`, `ExtensionSpring`, `TorsionSpring`, or an
inverse-design result carrying one as `.spring`.

The file stores the *inputs* the spring was built from (material, wire
diameter, geometry, recorded positions). Loading replays them through the
class's own `set_geometry`/`add_load_position`, so the values are recomputed
by your installed version of the library. A `results` section (on by default)
and, for curve-fit design results, a `requested_curve` section are added for
humans and other tools; they are never read back. A
`CompressionSpringGeneral` profile is sampled at `profile_points` positions
and rebuilt by linear interpolation (exact for linear tapers). The material
must exist in the recipient's `materials.csv`.

| Function | Description |
|---|---|
| `save_model(spring, path, include_results=True, profile_points=50, indent=2)` | Write the JSON file; returns `path`. |
| `load_model(path)` | Read a file written by `save_model` and return the rebuilt spring. |
| `export_model(spring, include_results=True, profile_points=50)` / `import_model(data)` | Same, as an in-memory `dict`. |
| `model_to_json(spring, include_results=True, profile_points=50, indent=2)` / `model_from_json(text)` | Same, as a JSON string. |

```python
from springcalc import save_model, load_model

save_model(spring, "my_spring.json")
same_spring = load_model("my_spring.json")
print(same_spring.get_spring_data()["spring_constant"])
```

### Advanced: variable-geometry springs

`VariableLinealSpring` and `CompressionSpringGeneral`
(`springcalc.lineal.generic_lineal` / `springcalc.lineal.generic_compression`)
model compression springs whose mean diameter and/or pitch vary along their
length (e.g. conical or barrel springs), by numerically integrating along the
helix instead of using the constant-geometry closed-form equations.
`CompressionSpringGeneral` is also exported as `springcalc.CompressionSpringGeneral`;
`VariableLinealSpring` (its base class) is only available from its module. Unlike `CompressionSpring`, this class has no active-coil
correction (no `.calculate_active_coils()`/`.nr_active_coils`): `.nr_coils`
is used directly wherever `CompressionSpring` would use its (always smaller)
active-coil count, so even for a constant-diameter, constant-pitch spring
its results (e.g. `.calculate_spring_constant()`) don't numerically match
`CompressionSpring`'s for the same `nr_coils` — `type_of_end` is accepted
(and stored) but doesn't otherwise affect the calculation here.

| Method | Description |
|---|---|
| `CompressionSpringGeneral(material, wire_diameter, **data)` | Create the spring. Set `.mean_diameter_init`, `.pitch_constant`, and `.free_length` for a constant-geometry spring, or... |
| `.establish_geometrical_function(f_mean_diameter, f_pitch)` | ...inject custom functions `h -> mean_diameter` and `h -> pitch` (both `Quantity -> Quantity`) for a true variable-geometry spring. |
| `.set_geometry(f_mean_diameter, f_pitch, free_length, type_of_end=None)` | One-call setup: calls `.establish_geometrical_function(f_mean_diameter, f_pitch)`, sets `.free_length` (**required**, must be a `Quantity`), and optionally `type_of_end` (one of `constants.COMPRESSION_SPRING_END_TYPES`, e.g. `"open_ground"`) — defaults to the spring's current value when omitted. |
| `.calculate_spring_properties(num_points=500)` | Compute every derived property (coils, spring constant, wire length, representative Wahl factor, solid length); returns `.get_spring_data()`. |
| `.get_spring_data()` | `dict` with all computed spring properties. |
| `.calculate_theta_max()` | Total helix rotation angle (rad) needed to reach `free_length`; also updates `.nr_coils`. |
| `.calculate_spring_constant(num_points=500)` | Equivalent stiffness, integrating the local flexibility along the entire helix (`.nr_coils`). Unlike `CompressionSpring`, this class has no active-coil correction — end coils aren't excluded, so results are only comparable to `CompressionSpring`'s for end types where that correction is zero. |
| `.calculate_wire_length(num_points=500)` | Total wire length, integrating the 3D arc length along the helix. |
| `.calculate_solid_length()` | Solid (fully compressed) length, accounting for coil telescoping/nesting when the diameter varies enough. |
| `.get_3d_plot(num_points=500, show=False, isometric=True)` | Renders the helix centerline in 3D, following the actual `f_mean_diameter`/`f_pitch` functions (so variable geometries show up as a non-uniform helix); returns a base64 PNG. Defaults to an orthographic isometric view. |
| `.simulate_progressive_compression(max_deflection, steps=100, num_points=500, capture_geometry=False)` | Step-by-step compression simulation that detects coil-to-coil (oblique) contact; returns `(deflection, force, instantaneous_stiffness)` arrays. With `capture_geometry=True`, also returns a 4th value: `{"thetas", "z_history"}`, the instantaneous coil shape at every step (used by `CompressionAnimator`, see [below](#animating-progressive-compression)). |
| `.get_progressive_compression_graph(deflection, force, show=False)` | Plots the result of `simulate_progressive_compression`; returns a base64 PNG. |
| `.get_h_theta_development(num_points=500, theta_start=0 rad, theta_end=None)` | `(thetas, zs)` arrays of the helix centerline (winding angle vs. axial position); used by `get_3d_plot` and the STEP export. |
| `.add_load_position(length)` / `.empty_tables()` / `.get_data_positions()` / `.get_data_travels()` | Record/clear/read working positions, as on `CompressionSpring`. `length` is a `Quantity`. |
| `.get_forces_vs_position_graph(show=False, required_curve=None)` / `.get_forces_vs_travel_graph(show=False, required_curve=None)` | Load curves from the progressive simulation (so contact stiffening shows up); return base64 PNGs. The recorded load positions are drawn in red or, if `required_curve=(travel, load)` is given (mm/N or `Quantity`), those required points instead. |
| `.get_diameter_vs_position_graph(show=False)` | Outer diameter curve; returns a base64 PNG. |
| `.create_goodman_diagram(show=False)` / `.get_stress_max()` / `.get_stress_min()` / `.get_load_max()` / `.get_load_min()` | Fatigue analysis and extremes across recorded positions, as on `CompressionSpring`. |
| `.initial_force` | Pre-load added to every computed load (default 0 N; set by the curve-fit inverse designers as `pretension_load`). |

```python
from springcalc import Material
from springcalc.pymodels.units import ureg
from springcalc.lineal.generic_compression import CompressionSpringGeneral

material = Material(material_name="SH")
spring = CompressionSpringGeneral(material=material, wire_diameter=2.0)
spring.set_geometry(
    f_mean_diameter=lambda h: 20 * ureg.mm,
    f_pitch=lambda h: 6 * ureg.mm,
    free_length=60 * ureg.mm,
    type_of_end="open_ground",     # optional; this is the default
)

spring.calculate_theta_max()
print(spring.calculate_spring_constant())   # matches G*d^4/(8*D^3*n) for constant geometry (n = nr_coils, 10 here)

deflection, force, stiffness = spring.simulate_progressive_compression(max_deflection=20 * ureg.mm, steps=20)
print(force[-1])   # ~40.75 N (still in the linear regime at 20mm out of 60mm free length)
```

### Animating progressive compression

`CompressionAnimator` (`springcalc.lineal.animation.CompressionAnimator`, also
exported as `springcalc.CompressionAnimator`) renders
`simulate_progressive_compression`'s result as an animated GIF of the coils
closing up under load, reusing the same helix geometry as `get_3d_plot`. It
takes any `VariableLinealSpring` (e.g. `CompressionSpringGeneral`). Saving is
done with matplotlib's `PillowWriter`, so no extra system dependency (like
`ffmpeg`) is required.

| Method | Description |
|---|---|
| `CompressionAnimator(spring)` | Wrap a `CompressionSpringGeneral` (or other `VariableLinealSpring`) instance. |
| `.create_gif(max_deflection, output_path="animation.gif", steps=60, num_points=300, fps=12, isometric=True)` | Runs `simulate_progressive_compression(capture_geometry=True)` internally and writes the resulting animation to `output_path`. Returns `output_path`. Axis limits are fixed from the free-state geometry so the camera doesn't jump between frames. |

```python
from springcalc import Material
from springcalc.pymodels.units import ureg
from springcalc.lineal.generic_compression import CompressionSpringGeneral
from springcalc.lineal.animation import CompressionAnimator

material = Material(material_name="SH")
spring = CompressionSpringGeneral(material=material, wire_diameter=2.0)
spring.set_geometry(f_mean_diameter=lambda h: 20 * ureg.mm, f_pitch=lambda h: 6 * ureg.mm, free_length=60 * ureg.mm)

animator = CompressionAnimator(spring)
animator.create_gif(max_deflection=25 * ureg.mm, output_path="compression.gif")
```

### Inverse design

`springcalc.inverse_calc` works backwards from a target spring *rate* or a
target force-displacement *curve* to a buildable geometry, instead of
computing properties from geometry you already chose. It can also
[fit a whole assembly](#fitting-an-assembly-to-a-force-displacement-curve) to a
curve. All four designers can
be imported from `springcalc.inverse_calc`; the first three are also exported
from the top-level `springcalc` package. Their input/result classes
(`Requirements`, `CompressionCurveRequirements`, the `...Design` results) and
helper functions live in the individual modules shown below. All four
designers search the standard wire diameter series
(`springcalc.pymodels.wire_characteristics.get_standard_wire_diameters()`), score candidates against a target fatigue
safety factor (via `GoodmanAnalyzer`), and rebuild/verify the winning design
with the library's normal spring classes before returning it — so the
returned `.spring` behaves exactly like a spring you built by hand.

#### Cylindrical spring from two (or more) rate points

`CompressionSpringInverseDesigner`
(`springcalc.inverse_calc.lineal_comp_inv`) finds the wire diameter and mean
diameter of a standard (constant-diameter, constant-pitch) `CompressionSpring`
that reproduces a target rate while landing the safety factor as close as
possible to a target value. The number of coils is always solved so the rate
matches exactly; for each standard wire diameter, the mean diameter that hits
the safety-factor target is found by 1-D root finding.

| Member | Description |
|---|---|
| `Requirements(material, safety_factor, length1=None, length2=None, force1=None, force2=None, csv_path=None)` | Design brief. Give either `length1`/`length2`/`force1`/`force2` (two exact length/force points) or `csv_path` (a CSV with `length`,`force` columns, mm/N, fit by least squares) — not both. Also used by the conical designers below. |
| `CompressionSpringInverseDesigner(requirements, type_of_end="closed_ground", spring_index_bounds=(4.5, 12.0), wire_diameter_bounds=(0.0, inf), min_active_coils=2.0, number_cycles=1_000_000, shot_peening=False)` | Construct the designer. |
| `.design()` | Runs the search and returns an `InverseCompressionDesign`. |
| `InverseCompressionDesign.spring` | The winning, fully built `CompressionSpring` (load positions already added at the two extreme lengths). |
| `.wire_diameter` / `.mean_diameter` / `.free_length` / `.nr_coils` / `.spring_index` / `.spring_constant` | Resulting geometry, as `Quantity`/`float`. |
| `.safety_factor` / `.safety_factor_target` / `.safety_factor_error` | Achieved vs. target safety factor (`error` is positive when more conservative than requested). |
| `.candidates` | `list[CandidateDesign]`, one per standard wire diameter tried (valid or not), for traceability. |

```python
from springcalc.inverse_calc.lineal_comp_inv import CompressionSpringInverseDesigner, Requirements
from springcalc.pymodels.material import Material

material = Material(material_name="SL")
requirements = Requirements(
    material=material, safety_factor=1.5,
    length1=60, force1=200,   # more compressed, higher-force point
    length2=90, force2=50,    # less compressed, lower-force point
)
result = CompressionSpringInverseDesigner(requirements).design()

print(result.wire_diameter, result.mean_diameter, result.nr_coils)
print(result.safety_factor, result.safety_factor_error)
```

#### Conical (tapered) spring from two (or more) rate points

`ConicalCompressionSpringInverseDesigner`
(`springcalc.inverse_calc.conical_comp_inv`) is the same idea, but for a
linearly-tapered (diameter *and* pitch) conical spring built on
`CompressionSpringGeneral`. The rate and safety-factor equations alone leave
the taper shape (`tau_D` = D_end/D_start, `tau_p` = p_end/p_start) free, so
the extra degree of freedom is resolved by minimizing solid length — i.e.
preferring the most compact (most telescoping) taper, the usual reason to
choose a conical spring at all. For each standard wire diameter, the taper
shape is searched on a grid and locally polished (Nelder-Mead).

| Member | Description |
|---|---|
| `ConicalCompressionSpringInverseDesigner(requirements, type_of_end="open_ground", spring_index_bounds=(4.5, 12.0), taper_ratio_bounds=(0.3, 1.0), pitch_ratio_bounds=(0.3, 3.0), wire_diameter_bounds=(0.0, inf), min_coils=2.0, shape_grid_resolution=9, number_cycles=1_000_000, shot_peening=False)` | Construct the designer with the same `Requirements` used above. |
| `.design()` | Runs the search and returns a `ConicalInverseCompressionDesign`. |
| `ConicalInverseCompressionDesign.spring` | The winning, fully built `CompressionSpringGeneral`. |
| `.diameter_start` / `.diameter_end` / `.pitch_start` / `.pitch_end` / `.free_length` / `.nr_coils` / `.solid_length` / `.spring_constant` | Resulting geometry, as `Quantity`/`float`. |
| `.safety_factor` / `.safety_factor_target` / `.safety_factor_error` | Achieved vs. target safety factor. |
| `.candidates` | `list[ShapeCandidate]`, best taper shape per standard wire diameter tried. |
| `linear_profile(start_mm, end_mm, free_length_mm)` | Module function: builds a `f_mean_diameter`/`f_pitch`-compatible closure for a linearly-varying quantity — handy for feeding the winning geometry into `CompressionSpringGeneral.set_geometry()` directly. |

```python
from springcalc.inverse_calc.conical_comp_inv import ConicalCompressionSpringInverseDesigner
from springcalc.inverse_calc.lineal_comp_inv import Requirements
from springcalc.pymodels.material import Material

material = Material(material_name="SL")
requirements = Requirements(material=material, safety_factor=1.2,
                            length1=60, force1=200, length2=90, force2=50)
result = ConicalCompressionSpringInverseDesigner(requirements).design()

print(result.diameter_start, result.diameter_end)
print(result.pitch_start, result.pitch_end)
print(result.solid_length)
```

#### Conical (tapered) spring fit to a full force-displacement curve

`ConicalCurveCompressionSpringInverseDesigner`
(`springcalc.inverse_calc.conical_curve_comp_inv`) fits a conical spring's
wire diameter, free length, and diameter/pitch taper to an entire target
force-vs-displacement curve (rather than just two points), so it can capture
progressive stiffening from coil-to-coil contact. There's no closed form for
this, so it's a regression: `scipy.optimize.differential_evolution` searches
the 6-parameter space (wire diameter, free length, D_start, D_end, p_start,
p_end), minimizing curve RMSE plus a soft safety-factor term plus a geometry
penalty, using a fast closed-form contact simulation; the winning wire
diameter is then snapped to the standard series and the rest locally
re-fit before the final design is rebuilt with the real, general
`CompressionSpringGeneral` machinery.

| Member | Description |
|---|---|
| `CompressionCurveRequirements(material, safety_factor, csv_path)` | Design brief: `csv_path` is a CSV with `displacement`,`load` columns (mm, N; `load` can also be called `force`) — `displacement` is travel from the free length, not an absolute position. |
| `load_target_curve(csv_path)` | Module function: reads and sorts the target curve; returns `(displacement, load)` numpy arrays. |
| `ConicalCurveCompressionSpringInverseDesigner(requirements, type_of_end="open_ground", spring_index_bounds=(4.5, 12.0), wire_diameter_bounds=(0.3, 10.0), diameter_bounds=(3.0, 150.0), pitch_bounds=(0.3, 40.0), free_length_margin=(1.05, 3.0), min_coils=2.0, safety_factor_weight=1.0, penalty_weight=0.05, search_num_points=60, search_steps=60, final_num_points=500, final_steps=500, maxiter=60, popsize=15, seed=None, number_cycles=1_000_000, shot_peening=False, max_solid_length=None)` | Construct the designer. `seed` makes the regression reproducible. `max_solid_length` (mm or a `Quantity`) limits the solid length; raises `ValueError` if no design meets it. |
| `.design()` | Runs the regression and returns a `ConicalCurveInverseDesign`. |
| `ConicalCurveInverseDesign.spring` | The winning, fully built `CompressionSpringGeneral`. |
| `.wire_diameter` / `.diameter_start` / `.diameter_end` / `.pitch_start` / `.pitch_end` / `.free_length` / `.nr_coils` / `.solid_length` | Resulting geometry, as `Quantity`/`float`. |
| `.pretension_load` | Constant load offset fitted when the target curve doesn't start at zero load (stored on the spring as `.initial_force`). |
| `.safety_factor` / `.safety_factor_target` / `.safety_factor_error` | Achieved vs. target safety factor. |
| `.curve_rmse` / `.curve_rmse_relative` | Fit quality: RMSE between the simulated and target curves (`Quantity` in N), and that RMSE relative to the target curve's typical load magnitude. |
| `.target_displacement` / `.target_load` / `.simulated_displacement` / `.simulated_load` | Both curves as numpy arrays, ready to plot against each other. |

```python
from springcalc.inverse_calc.conical_curve_comp_inv import (
    CompressionCurveRequirements, ConicalCurveCompressionSpringInverseDesigner,
)
from springcalc.pymodels.material import Material

material = Material(material_name="SL")
requirements = CompressionCurveRequirements(
    material=material, safety_factor=1.3, csv_path="target_curve.csv",  # displacement,load columns (mm, N)
)
result = ConicalCurveCompressionSpringInverseDesigner(requirements, seed=0).design()

print(result.curve_rmse, result.curve_rmse_relative)
print(result.diameter_start, result.diameter_end, result.pitch_start, result.pitch_end)
```

#### General (arbitrary-profile) spring fit to a full force-displacement curve

`GeneralCompressionSpringInverseDesigner`
(`springcalc.inverse_calc.general_comp_inv`) is the same curve-fitting idea as
`ConicalCurveCompressionSpringInverseDesigner`, but for a mean-diameter and
pitch profile that isn't restricted to a straight taper: `D(h)` and `p(h)` are
each a monotone cubic (PCHIP) spline through `num_control_points` free
values, able to represent a barrel/hourglass shape or a non-monotonically
varying pitch, not just two tapered ends. A spline profile has no closed-form
winding-angle mapping, so unlike the conical curve designer, every candidate
the search evaluates is simulated with the library's real, general
(root-solve-based) machinery — expect this search to take minutes to hours
rather than seconds, and prefer `ConicalCurveCompressionSpringInverseDesigner`
whenever a simple taper already fits the target curve.

| Member | Description |
|---|---|
| `GeneralCompressionSpringInverseDesigner(requirements, type_of_end="open_ground", num_control_points=4, spring_index_bounds=(4.5, 12.0), wire_diameter_bounds=(0.3, 10.0), diameter_bounds=(3.0, 150.0), pitch_bounds=(0.3, 40.0), free_length_margin=(1.05, 3.0), min_coils=2.0, safety_factor_weight=1.0, penalty_weight=0.05, search_num_points=20, search_steps=15, final_num_points=500, final_steps=500, maxiter=15, popsize=6, polish_maxiter=60, seed=None, workers=1, number_cycles=1_000_000, shot_peening=False, max_solid_length=None)` | Construct the designer with the same `CompressionCurveRequirements` used by the conical curve designer. `workers` parallelizes the global search across processes (default 1). `max_solid_length` (mm or a `Quantity`) limits the solid length; raises `ValueError` if no design meets it. |
| `.design()` | Runs the regression and returns a `GeneralCurveInverseDesign`. |
| `GeneralCurveInverseDesign.spring` | The winning, fully built `CompressionSpringGeneral`. |
| `.diameter_control_points` / `.pitch_control_points` / `.control_positions` | The fitted profile's control values (`Quantity` arrays) and the axial positions (`Quantity`, mm) they sit at — there's no single start/end pair for a general shape. |
| `.diameter_at(h)` / `.pitch_at(h)` | Evaluate the fitted spline at any axial position `h` (a `Quantity`). |
| `.wire_diameter` / `.free_length` / `.nr_coils` / `.solid_length` | Resulting geometry, as `Quantity`/`float`. |
| `.pretension_load` | Fitted constant load offset, same meaning as for the conical curve designer. |
| `.safety_factor` / `.safety_factor_target` / `.safety_factor_error` | Achieved vs. target safety factor. |
| `.curve_rmse` / `.curve_rmse_relative` | Fit quality, same meaning as the conical curve designer's fields. |
| `.target_displacement` / `.target_load` / `.simulated_displacement` / `.simulated_load` | Both curves as numpy arrays. |
| `spline_profile(control_h_mm, control_values_mm, free_length_mm)` | Module function: builds a `f_mean_diameter`/`f_pitch`-compatible closure for a PCHIP spline through control points — handy for feeding the winning geometry into `CompressionSpringGeneral.set_geometry()` directly. |

```python
from springcalc.inverse_calc.conical_curve_comp_inv import CompressionCurveRequirements
from springcalc.inverse_calc.general_comp_inv import GeneralCompressionSpringInverseDesigner
from springcalc.pymodels.material import Material

material = Material(material_name="SL")
requirements = CompressionCurveRequirements(
    material=material, safety_factor=1.3, csv_path="target_curve.csv",  # displacement,load columns (mm, N)
)
result = GeneralCompressionSpringInverseDesigner(requirements, seed=0).design()

print(result.curve_rmse, result.curve_rmse_relative)
print(result.diameter_control_points, result.pitch_control_points)
print(result.diameter_at(result.free_length / 2))
```

#### Fitting an assembly to a force-displacement curve

`fit_assembly_to_curve` (`springcalc.inverse_calc.assembly_curve_fit`, also
exported from `springcalc`) adjusts the springs of an
[assembly](#spring-assemblies) so that its load curve follows a target one.
You choose the arrangement and a starting set of springs; the material and end
type of each spring are kept.

What is adjusted depends on the assembly's `required_safety_factor`:

- **Not set:** only the number of coils and the free length of each spring.
  The wire and mean diameters stay as they are, and stress is not limited.
- **Set:** the wire diameter (standard sizes) and the mean diameter are chosen
  too. The curve is first fitted with ideal springs to find the constant and
  the forces each one needs; `CompressionSpringInverseDesigner` then tries every
  standard wire, designs below the required factor are discarded, and the one
  with the mean diameter closest to the original is kept (or the shortest when
  solid, if those don't fit). Finally, the curve is fitted again and the
  factors are checked on the real springs. A nested assembly can have its own
  factor; otherwise it takes the one of the assembly that contains it.

| Member | Description |
|---|---|
| `fit_assembly_to_curve(assembly, csv_path, coils_bounds=(3.0, 30.0), max_free_length=None, preloaded=None, maxiter=300, popsize=15, seed=0)` | Returns an `AssemblyCurveFit`; `assembly` is not modified. The CSV has `displacement` (mm) and `load` or `force` (N) columns. The displacement starts at the free length or, for `OpposingSprings`, at the equilibrium position (and the load is the external force). `max_free_length` (mm) defaults to three times the longest of the springs and the target displacement. `preloaded` also fits an initial compression; by default, only if the curve starts at zero displacement with a load. Raises `ValueError` if no valid design is found. |
| `AssemblyCurveFit.assembly` | New assembly, of the same type, with the fitted springs. |
| `.curve_rmse` / `.curve_rmse_relative` | RMSE between both curves (`Quantity` in N), and relative to the maximum target load. |
| `.safety_factors` | Fatigue safety factor of every single spring along the curve. |
| `.initial_travel` | Compression at zero displacement (0 mm unless `preloaded`). |
| `.target_displacement` / `.target_load` / `.simulated_load` | Target curve and fitted loads, as numpy arrays. |
| `.get_curve_graph(show=False)` | Target and fitted curves; returns a base64 PNG. |

```python
from springcalc import ParallelSprings, SeriesSprings, fit_assembly_to_curve

# a, b and c are the springs of the Spring assemblies example
system = SeriesSprings(springs=[ParallelSprings(springs=[a, b]), c],
                       required_safety_factor=1.5)
fit = fit_assembly_to_curve(system, "target_curve.csv")   # displacement,load columns (mm, N)

print(fit.curve_rmse_relative)    # e.g. 0.02 -> 2 % of the maximum load
print(fit.safety_factors)         # all of them >= 1.5
pair, base = fit.assembly.springs
print(base.wire_diameter, base.mean_diameter, base.nr_coils, base.free_length)
```

An assembly can only bend its curve where a spring joins or becomes solid, so
a very progressive target needs more springs, or a
[conical spring](#conical-tapered-spring-fit-to-a-full-force-displacement-curve).
Several sets of springs can give the same curve; the result is the one closest
to the springs you started from.

### Other helpers

All exported from the top-level `springcalc` package.

| Member | Description |
|---|---|
| `get_materials_dataframe()` | The full `materials.csv` table as a pandas `DataFrame`. |
| `get_wire_tolerance(wire_diameter)` | Manufacturing tolerance for a wire diameter (same value as `WireCharacteristics.diameter_tolerance`). |
| `get_RMa_range(material, wire_diameter)` | `(RMa_min, RMa_max)` tensile-strength range for a material and wire diameter. |
| `COMPRESSION_SPRING_END_TYPES` | Valid `type_of_end` values: `{1: "open_ground", 2: "closed_ground", 3: "open_unground", 4: "closed_unground"}`. |
| `interactive_backend(show)` | Context manager the plotting methods use for `show=True`: it temporarily switches matplotlib from the headless `Agg` backend to an available GUI backend (Tk/Qt/GTK), then switches back. |
| `ureg` | The shared `pint` unit registry (same as `springcalc.pymodels.units.ureg`). |
| `__version__` | Installed package version. |

## Tests

```bash
uv run pytest
```

## Retraining the regression models

The included JSON coefficient files are already fitted. To regenerate them:

```bash
uv run python scripts/regresiones/factor_f/factor_f.py
```
