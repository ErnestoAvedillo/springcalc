"""PDF report for assemblies of compression springs.

First the assembly as a whole: arrangement, data, the springs side by side,
load curves and how the load is shared. Then the complete SpringPDFReport of
every spring, at the lengths it really has while the assembly works.
"""
import base64
import io
from typing import Optional, Sequence, Union

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, Spacer, TableStyle

from .pdf_report import BasePDFReport, SpringPDFReport, _fmt
from ..assembly.opposing_spring import OpposingSprings
from ..assembly.parallel_spring import ParallelSprings
from ..assembly.series_spring import SeriesSprings
from ..assembly.spring_assembly import SingleSpring, SpringAssembly
from ..lineal.compresion import CompressionSpring
from ..lineal.generic_compression import CompressionSpringGeneral
from ..pymodels.positions import LinearPositionsTable
from ..pymodels.units import ureg

_ASSEMBLY_NAMES = {SeriesSprings: "Series", ParallelSprings: "Parallel", OpposingSprings: "Opposing"}
_LOAD_COLUMNS = 5    # springs per load-sharing table, so that it fits in the page
_WORKING_POINTS = 9  # points of the tables when the user gives none
_SOLID_TOLERANCE = 1e-3  # mm


class AssemblyPDFReport(BasePDFReport):
    """Generates a PDF report of an assembly and of each of its springs.

    Usage::

        AssemblyPDFReport(system, title="Valve springs").build("report.pdf")

    `assembly` is a SeriesSprings, ParallelSprings (nested or not) or
    OpposingSprings, or the result of `fit_assembly_to_curve`, in which case
    the report also compares the target curve with the calculated one.

    `positions` are the working points (mm): total lengths, or positions of
    the part in OpposingSprings. The loads and safety factors of the report
    are those between the first and the last. By default, the target curve
    of the fit or, without one, the whole travel until solid.

    `names` are the names of the springs, in order (left side first)."""

    def __init__(self, assembly: Union[SpringAssembly, OpposingSprings],
                 title: Optional[str] = None,
                 positions: Optional[Sequence] = None,
                 names: Optional[Sequence[str]] = None):
        super().__init__(title or "Spring Assembly Report")
        self._table_header_style = ParagraphStyle(
            "TableHeader", parent=self.styles["Normal"], alignment=TA_CENTER,
            fontName="Helvetica-Bold", fontSize=9, textColor=colors.white)
        fit = assembly if hasattr(assembly, "assembly") else None
        self.assembly = fit.assembly if fit else assembly
        if not isinstance(self.assembly, (SpringAssembly, OpposingSprings)):
            raise ValueError("The assembly must be SeriesSprings, ParallelSprings or OpposingSprings.")
        self.opposing = isinstance(self.assembly, OpposingSprings)

        # Position (length or part position) without load; travel starts here
        self._origin = (self.assembly.equilibrium_position if self.opposing
                        else self.assembly.free_length).to("mm").magnitude
        if fit:
            self._initial_travel = fit.initial_travel.to("mm").magnitude
            self.required_curve = (np.asarray(fit.target_displacement, dtype=float),
                                   np.asarray(fit.target_load, dtype=float))
        self.points = self._working_points(positions)

        # One row per working point: total force and load of each spring
        states = [self._state(x) for x in self.points]
        self.springs = [spring for spring, _ in states[0][1]]
        self.forces = np.array([force for force, _ in states])
        self.loads = np.array([[load for _, load in loads] for _, loads in states])
        self.safety_factors = [
            SpringAssembly._safety_factor(spring, loads.min(), loads.max())
            for spring, loads in zip(self.springs, self.loads.T)]
        self.names = list(names) if names else [f"Spring {i + 1}" for i in range(len(self.springs))]
        if len(self.names) != len(self.springs):
            raise ValueError(f"The assembly has {len(self.springs)} springs, but {len(self.names)} names were given.")

    # --- Calculations -----------------------------------------------------

    def _working_points(self, positions) -> np.ndarray:
        """Working points (mm), in the order in which the assembly travels."""
        assembly = self.assembly
        if positions is not None:
            validate = (assembly._validate_position if self.opposing
                        else lambda x: assembly._validate_length(x).magnitude)
            points = [float(validate(x)) for x in positions]
        elif self.required_curve is not None:
            displacement = self.required_curve[0]
            points = self._position_at(np.linspace(displacement.min(), displacement.max(), _WORKING_POINTS))
        else:
            ends = assembly.position_range if self.opposing else (assembly.solid_length, assembly.free_length)
            points = np.linspace(*(end.to("mm").magnitude for end in ends), _WORKING_POINTS)
        points = np.unique(points)
        if len(points) < 2:
            raise ValueError("The report needs at least two different positions.")
        return points if self.opposing else points[::-1]

    def _position_at(self, displacement):
        """Length or part position at a displacement of the target curve."""
        travel = displacement + self._initial_travel
        return self._origin + travel if self.opposing else self._origin - travel

    def _state(self, x) -> tuple:
        """Total force (N) and (spring, load) of every spring at a position.
        In opposing springs, the force is the external one that holds the part."""
        if self.opposing:
            positions, net_forces = self.assembly._net_force_curve()
            return -float(np.interp(x, positions, net_forces)), self.assembly._spring_loads(x)
        force = float(SpringAssembly._force_at(self.assembly._load_curve(), x))
        return force, SpringAssembly._spring_loads(self.assembly, x)

    def _calculated_loads_at(self, travel_mm):
        return np.array([self._state(x)[0] for x in self._position_at(travel_mm)])

    @staticmethod
    def _spring_length(spring, load) -> float:
        return float(SpringAssembly._length_at(SpringAssembly._member_curve(spring), load))

    @staticmethod
    def _outer_diameter(spring):
        """Outer diameter of the free spring, or of its largest coil."""
        mean = (spring.f_mean_diameter(spring.largest_coil_height())
                if isinstance(spring, CompressionSpringGeneral) else spring.mean_diameter)
        return mean + spring.wire_diameter

    def _spring_at_work(self, spring, loads) -> SingleSpring:
        """Copy of a spring (the original is not modified) whose load
        positions are the ones it has inside the assembly."""
        if isinstance(spring, CompressionSpringGeneral):
            copy = spring.model_copy(update={"positions": LinearPositionsTable()})
        else:
            copy = CompressionSpring(spring.material, spring.wire_diameter,
                                     type_of_end=spring.type_of_end, coating=spring.coating)
            copy.number_cycles = spring.number_cycles
            copy.shot_peening = spring.shot_peening
            copy.set_geometry(mean_diameter=spring.mean_diameter, nr_coils=spring.nr_coils,
                              free_length=spring.free_length)
        lengths = [max(self._spring_length(copy, load), copy.solid_length.to("mm").magnitude) for load in loads]
        for length in sorted(set(np.round(lengths, 6)), reverse=True):
            # Rounding must not push the length out of the limits of the spring
            length = min(max(float(length) * ureg.mm, copy.solid_length), copy.free_length)
            copy.add_load_position(length)
        return copy

    # --- Graphs -----------------------------------------------------------

    @staticmethod
    def _figure_to_b64(figure) -> str:
        buf = io.BytesIO()
        figure.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        plt.close(figure)
        return base64.b64encode(buf.getvalue()).decode()

    def _arrangement_graph(self) -> str:
        """Sketch of the assembly: series stacked, parallel side by side."""
        figure, axis = plt.subplots(figsize=(6, 3.2))
        axis.set_axis_off()
        names = iter(self.names)

        def draw(member, x, y, width, height):
            if isinstance(member, SingleSpring):
                axis.add_patch(Rectangle((x, y), width, height, facecolor="#d6e4f0", edgecolor="#2c3e50"))
                axis.text(x + width / 2, y + height / 2, next(names), ha="center", va="center", fontsize=9)
                return
            axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor="grey", linestyle="--"))
            label = 0.09
            axis.text(x + 0.01, y + height - label / 2, _ASSEMBLY_NAMES[type(member)],
                      va="center", fontsize=8, color="dimgrey")
            gap = 0.015
            x, y, width, height = x + gap, y + gap, width - 2 * gap, height - label - gap
            if isinstance(member, OpposingSprings):
                part = 0.12 * width
                side = (width - part) / 2
                draw(member.left, x, y, side - gap, height)
                axis.add_patch(Rectangle((x + side, y), part, height, facecolor="lightgrey", edgecolor="black"))
                axis.text(x + width / 2, y + height / 2, "Part", ha="center", va="center", fontsize=9)
                draw(member.right, x + side + part + gap, y, side - gap, height)
                return
            size = len(member.springs)
            for i, spring in enumerate(member.springs):
                if isinstance(member, SeriesSprings):
                    step = height / size
                    draw(spring, x, y + height - (i + 1) * step, width, step - (gap if i < size - 1 else 0))
                else:
                    step = width / size
                    draw(spring, x + i * step, y, step - (gap if i < size - 1 else 0), height)

        draw(self.assembly, 0, 0, 1, 1)
        axis.set_xlim(-0.01, 1.01)
        axis.set_ylim(-0.01, 1.01)
        return self._figure_to_b64(figure)

    def _load_graph(self) -> str:
        """Load of the assembly and of each spring along the working range."""
        points = np.linspace(self.points[0], self.points[-1], 300)
        states = [self._state(x) for x in points]
        travel = np.abs(points - self._origin) if not self.opposing else points
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for i, name in enumerate(self.names):
            axis.plot(travel, [loads[i][1] for _, loads in states], "--", linewidth=1.3, label=name)
        axis.plot(travel, [force for force, _ in states], color="black", linewidth=2.2, zorder=1,
                  label="External force" if self.opposing else "Assembly")
        if self.required_curve is not None:
            required = self._position_at(self.required_curve[0])
            axis.plot(required if self.opposing else self._origin - required, self.required_curve[1],
                      "o", color="red", markersize=4, label="Required")
        axis.set_xlabel("Part position (mm)" if self.opposing else "Travel (mm)")
        axis.set_ylabel("Load (N)")
        axis.legend()
        axis.grid(True)
        return self._figure_to_b64(figure)

    # --- Sections ---------------------------------------------------------

    def _build_arrangement(self):
        return [Paragraph("Arrangement", self._section_style),
                self._b64_to_image(self._arrangement_graph(), width=130 * mm)]

    def _build_data_table(self):
        assembly = self.assembly
        rows = [["Property", "Value"],
                ["Arrangement", _ASSEMBLY_NAMES[type(assembly)]],
                ["Number of springs", str(len(self.springs))],
                ["Spring constant, all springs working", _fmt(assembly.spring_constant.to("N/mm"))]]
        if self.opposing:
            start, end = assembly.position_range
            rows += [["Total length", _fmt(assembly.total_length)],
                     ["Part thickness", _fmt(assembly.part_thickness)],
                     ["Part position at rest", _fmt(assembly.equilibrium_position)],
                     ["Preload at rest", _fmt(assembly.equilibrium_force, 1)],
                     ["Possible part positions", f"{_fmt(start, 2)} to {_fmt(end, 2)}"]]
        else:
            rows += [["Free length", _fmt(assembly.free_length)],
                     ["Solid length", _fmt(assembly.solid_length)]]
        label = "Working part positions" if self.opposing else "Working lengths"
        rows += [[label, f"{_fmt(self.points[0], 2)} to {_fmt(self.points[-1], 2)} mm"],
                 ["Working force", f"{_fmt(self.forces.min(), 1)} to {_fmt(self.forces.max(), 1)} N"],
                 ["Lowest safety factor", _fmt(min(self.safety_factors), 2)],
                 ["Required safety factor", _fmt(assembly.required_safety_factor, 2)]]
        return [Paragraph("Assembly data", self._section_style), self._styled_table(rows)]

    def _build_springs_table(self):
        rows = [["Spring", "Material", "Wire\n(mm)", "Outer Ø\n(mm)", "Total\ncoils", "Free\n(mm)",
                 "Solid\n(mm)", "k\n(N/mm)", "Max. load\n(N)", "Safety\nfactor"]]
        for name, spring, loads, factor in zip(self.names, self.springs, self.loads.T, self.safety_factors):
            rows.append([Paragraph(name, self.styles["BodyText"]), spring.material.material_name,
                         _fmt(spring.wire_diameter.to("mm").magnitude, 2),
                         _fmt(self._outer_diameter(spring).to("mm").magnitude, 2),
                         _fmt(spring.nr_coils, 2),
                         _fmt(spring.free_length.to("mm").magnitude, 1),
                         _fmt(spring.solid_length.to("mm").magnitude, 1),
                         _fmt(spring.spring_constant.to("N/mm").magnitude, 2),
                         _fmt(loads.max(), 1), _fmt(factor, 2)])
        table = self._styled_table(rows, col_widths=[30 * mm] + [16 * mm] * 9)
        table.setStyle(TableStyle([("ALIGN", (1, 0), (-1, -1), "CENTER")]))
        return [Paragraph("Springs", self._section_style), table, Spacer(1, 3 * mm)]

    def _build_notes(self):
        """What has to be looked at, and what the calculation leaves out."""
        notes = []
        required = self._required_factors(self.assembly)
        for name, spring, loads, factor, minimum in zip(self.names, self.springs, self.loads.T,
                                                        self.safety_factors, required):
            solid = spring.solid_length.to("mm").magnitude
            if self._spring_length(spring, loads.max()) <= solid + _SOLID_TOLERANCE:
                notes.append(f"{name} becomes solid within the working range.")
            if loads.max() <= 0:
                notes.append(f"{name} carries no load within the working range.")
            if minimum and factor < minimum:
                notes.append(f"{name} has a safety factor of {_fmt(factor, 2)}, below the required {_fmt(minimum, 2)}.")
        notes.append("Buckling, the clearance between springs and the impact between coils are not checked.")
        return [Paragraph("Notes", self._section_style)] + [
            Paragraph(note, self.styles["Normal"], bulletText="•") for note in notes]

    @classmethod
    def _required_factors(cls, assembly, inherited=None) -> list:
        """Required safety factor of every spring, in order. A nested
        assembly without one takes that of the assembly that contains it."""
        required = assembly.required_safety_factor or inherited
        members = [assembly.left, assembly.right] if isinstance(assembly, OpposingSprings) else assembly.springs
        factors = []
        for member in members:
            factors += [required] if isinstance(member, SingleSpring) else cls._required_factors(member, required)
        return factors

    def _build_loads(self):
        elements = [Paragraph("Load curves", self._section_style),
                    self._b64_to_image(self._load_graph(), width=135 * mm),
                    Paragraph("Load of the assembly and of each spring", self._caption_style)]
        elements = [KeepTogether(elements)]
        first = ["Part position\n(mm)", "External\nforce (N)"] if self.opposing else ["Length\n(mm)", "Assembly\n(N)"]
        for start in range(0, len(self.springs), _LOAD_COLUMNS):
            block = slice(start, start + _LOAD_COLUMNS)
            rows = [first + [Paragraph(f"{name} (N)", self._table_header_style) for name in self.names[block]]]
            for x, force, loads in zip(self.points, self.forces, self.loads):
                rows.append([_fmt(x, 2), _fmt(force, 1)] + [_fmt(load, 1) for load in loads[block]])
            table = self._styled_table(rows, col_widths=[24 * mm] * len(rows[0]))
            table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            title = [] if start else [Paragraph("Load sharing", self._section_style)]
            elements.append(KeepTogether(title + [table, Spacer(1, 4 * mm)]))
        return elements

    def _build_story(self):
        story = self._build_header()
        story += self._build_arrangement()
        story += self._build_data_table()
        story.append(PageBreak())
        story += self._build_springs_table()
        story += self._build_notes()
        story += self._build_loads()
        required_table = self._build_required_vs_calculated_table()
        if required_table:
            story.append(PageBreak())
            story += required_table
        for name, spring, loads in zip(self.names, self.springs, self.loads.T):
            story.append(PageBreak())
            story += SpringPDFReport(self._spring_at_work(spring, loads), title=name)._build_story()
        return story

    @staticmethod
    def _draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(18 * mm, 10 * mm, doc.title)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()
