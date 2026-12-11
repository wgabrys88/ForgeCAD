"""OpenFOAM v2606 dictionaries for the thermal case, and ascii field readers. Lengths
arrive in mm and leave in m (blockMesh scale 0.001; topoSet boxes converted here)."""

from __future__ import annotations

import math
import re

HEAD = "FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj};\n}}\n"


def _file(obj, body, cls="dictionary"):
    return HEAD.format(cls=cls, obj=obj) + body + "\n"


def _m(box):
    return f"({box[0][0] / 1000:.6f} {box[1][0] / 1000:.6f} {box[2][0] / 1000:.6f}) ({box[0][1] / 1000:.6f} {box[1][1] / 1000:.6f} {box[2][1] / 1000:.6f})"


def _grading(planes, cell_mm):
    spans = [b - a for a, b in zip(planes, planes[1:])]
    counts = [max(1, math.ceil(s / cell_mm - 1e-9)) for s in spans]
    total_l, total_n = sum(spans), sum(counts)
    parts = " ".join(f"({s / total_l:.9f} {n / total_n:.9f} 1)" for s, n in zip(spans, counts))
    return total_n, f"({parts})"


def case_files(geo, materials, cell_mm, iterations, q_w, p0):
    (x0, x1), (y0, y1), (z0, z1) = geo["domain"]
    nx, gx = _grading(geo["planes"][0], cell_mm)
    ny, gy = _grading(geo["planes"][1], cell_mm)
    nz, gz = _grading(geo["planes"][2], cell_mm)
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    files = {}
    files["system/blockMeshDict"] = _file("blockMeshDict", f"""scale 0.001;
vertices ( {' '.join(f'({a} {b} {c})' for a, b, c in verts)} );
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading ({gx} {gy} {gz}) );
boundary
(
    ground {{ type wall; faces ((0 3 2 1)); }}
    open {{ type patch; faces ((4 5 6 7) (0 1 5 4) (3 7 6 2) (0 4 7 3) (1 2 6 5)); }}
);""")
    regions = sorted({r for _, r, _ in geo["solids"]})
    tube_outer = [(r, b) for e, r, b in geo["solids"] if e.part.shape == "tube"]
    actions = []
    for region in regions:
        boxes = " ".join(_m(b) for _, r, b in geo["solids"] if r == region)
        actions.append(f"{{ name {region}Set; type cellSet; action new; source boxToCell; boxes ({boxes}); }}")
        cut = [b for r, b in tube_outer if r != region] + geo["carve"]
        if cut:
            actions.append(f"{{ name {region}Set; type cellSet; action subtract; source boxToCell; boxes ({' '.join(_m(b) for b in cut)}); }}")
    actions.append(f"{{ name gasSet; type cellSet; action new; source cellToCell; sets ({' '.join(r + 'Set' for r in regions)}); }}")
    actions.append("{ name gasSet; type cellSet; action invert; }")
    for region in [*regions, "gas"]:
        actions.append(f"{{ name {region}; type cellZoneSet; action new; source setToCellZone; set {region}Set; }}")
    for e, axis, side, box, _area in geo["inlets"]:
        face = list(box)
        c = geo["domain"][axis][side]
        face[axis] = (c - 0.1, c + 0.1)
        actions.append(f"{{ name inletFaces; type faceSet; action new; source boxToFace; box {_m(face)}; }}")
    files["system/topoSetDict"] = _file("topoSetDict", "actions\n(\n    " + "\n    ".join(actions) + "\n);")
    files["system/createPatchDict"] = _file("createPatchDict", "pointSync false;\npatches\n(\n    { name inlet; patchInfo { type patch; } constructFrom set; set inletFaces; }\n);")
    bed, bed_box = geo["zones"][0]
    files["system/gas/topoSetDict"] = _file("topoSetDict", f"""actions
(
    {{ name bedSet; type cellSet; action new; source boxToCell; box {_m(bed_box)}; }}
    {{ name bed; type cellZoneSet; action new; source setToCellZone; set bedSet; }}
);""")
    files["system/controlDict"] = _file("controlDict", f"""application chtMultiRegionSimpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {iterations}; deltaT 1;
writeControl timeStep; writeInterval {iterations}; purgeWrite 0;
writeFormat ascii; writePrecision 7; writeCompression off; timeFormat general; timePrecision 6;
runTimeModifiable true;""")
    files["system/fvSchemes"] = _file("fvSchemes", _solid_schemes())
    files["system/fvSolution"] = _file("fvSolution", "")
    files["constant/g"] = _file("g", "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);", cls="uniformDimensionedVectorField")
    files["constant/regionProperties"] = _file("regionProperties", f"regions ( fluid (gas) solid ({' '.join(regions)}) );")
    air = materials["air"]
    files["constant/gas/thermophysicalProperties"] = _file("thermophysicalProperties", f"""thermoType {{ type heRhoThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }}
mixture {{ specie {{ molWeight {air['molar_mass']}; }} thermodynamics {{ Cp {air['cp']}; Hf 0; }} transport {{ mu {air['mu']}; Pr {air['pr']}; }} }}""")
    files["constant/gas/turbulenceProperties"] = _file("turbulenceProperties", "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }")
    m = bed.part.material.extra
    e, dp = m["voidage"], m["particle_diameter_mm"] / 1000
    d = 150 * (1 - e) ** 2 / (e ** 3 * dp ** 2)
    f = 3.5 * (1 - e) / (e ** 3 * dp)
    files["constant/gas/fvOptions"] = _file("fvOptions", f"""porosity
{{
    type explicitPorositySource;
    explicitPorositySourceCoeffs
    {{
        selectionMode cellZone; cellZone bed; type DarcyForchheimer;
        d ({d:.6g} {d:.6g} {d:.6g}); f ({f:.6g} {f:.6g} {f:.6g});
        coordinateSystem {{ origin (0 0 0); e1 (1 0 0); e3 (0 0 1); }}
    }}
}}
fire
{{
    type scalarSemiImplicitSource; selectionMode cellZone; cellZone bed; volumeMode absolute;
    sources {{ h ({q_w:.3f} 0); }}
}}""")
    files["system/gas/fvSchemes"] = _file("fvSchemes", """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss upwind;
    energy bounded Gauss upwind;
    div(phi,K) $energy; div(phi,h) $energy;
    turbulence bounded Gauss upwind;
    div(phi,k) $turbulence; div(phi,omega) $turbulence;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear uncorrected; }
interpolationSchemes { default linear; }
snGradSchemes { default uncorrected; }
wallDist { method meshWave; }""")
    files["system/gas/fvSolution"] = _file("fvSolution", f"""solvers
{{
    rho {{ solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0; }}
    p_rgh {{ solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }}
    "(U|h|k|omega)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-7; relTol 0.1; }}
}}
SIMPLE {{ momentumPredictor yes; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue {p0}; rhoMin 0.05; rhoMax 2; }}
relaxationFactors {{ fields {{ rho 1.0; p_rgh 0.7; }} equations {{ U 0.3; h 0.7; "(k|omega)" 0.7; }} }}""")
    for region in regions:
        mat = materials[region]
        files[f"constant/{region}/thermophysicalProperties"] = _file("thermophysicalProperties", f"""thermoType {{ type heSolidThermo; mixture pureMixture; transport constIso; thermo hConst; equationOfState rhoConst; specie specie; energy sensibleEnthalpy; }}
mixture {{ specie {{ molWeight 50; }} transport {{ kappa {mat['k']}; }} thermodynamics {{ Hf 0; Cp {mat['cp']}; }} equationOfState {{ rho {mat['rho']}; }} }}""")
        files[f"system/{region}/fvSchemes"] = _file("fvSchemes", _solid_schemes())
        files[f"system/{region}/fvSolution"] = _file("fvSolution", """solvers { h { solver PCG; preconditioner DIC; tolerance 1e-06; relTol 0.1; } }
SIMPLE { nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { h 0.7; } }""")
    return files


def _solid_schemes():
    return """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default none; laplacian(alpha,h) Gauss linear uncorrected; }
interpolationSchemes { default linear; }
snGradSchemes { default uncorrected; }"""


def _field(obj, cls, dims, internal, patches):
    body = f"dimensions {dims};\ninternalField uniform {internal};\nboundaryField\n{{\n"
    for name, spec in patches:
        body += f"    {name} {{ {spec} }}\n"
    return _file(obj, body + "}", cls=cls)


def field_files(regions, axis, side, velocity, t_in, ambient):
    ta = ambient["temperature_c"] + 273.15
    p0 = ambient["pressure_pa"]
    u = [0.0, 0.0, 0.0]
    u[axis] = velocity if side == 0 else -velocity
    uin = f"({u[0]} {u[1]} {u[2]})"
    k_in = 1.5 * (0.05 * velocity) ** 2
    om_in = math.sqrt(k_in) / (0.09 ** 0.25 * 0.0019)
    coupled = lambda r, method: (f'"{r}_to_.*"', f"type compressible::turbulentTemperatureCoupledBaffleMixed; Tnbr T; kappaMethod {method}; value uniform {ta};")
    S, V = "volScalarField", "volVectorField"
    out = {}
    g = "0.regions/gas/"
    out[g + "U"] = _field("U", V, "[0 1 -1 0 0 0 0]", "(0 0 0)", [
        ('".*"', "type noSlip;"), ("inlet", f"type fixedValue; value uniform {uin};"),
        ("open", "type pressureInletOutletVelocity; value uniform (0 0 0);")])
    out[g + "T"] = _field("T", S, "[0 0 0 1 0 0 0]", ta, [
        ('".*"', "type zeroGradient;"), coupled("gas", "fluidThermo"),
        ("ground", f"type fixedValue; value uniform {ta};"), ("inlet", f"type fixedValue; value uniform {t_in};"),
        ("open", f"type inletOutlet; inletValue uniform {ta}; value uniform {ta};")])
    out[g + "p_rgh"] = _field("p_rgh", S, "[1 -1 -2 0 0 0 0]", p0, [
        ('".*"', f"type fixedFluxPressure; value uniform {p0};"),
        ("open", f"type prghTotalPressure; p0 uniform {p0}; value uniform {p0};")])
    out[g + "p"] = _field("p", S, "[1 -1 -2 0 0 0 0]", p0, [('".*"', f"type calculated; value uniform {p0};")])
    out[g + "k"] = _field("k", S, "[0 2 -2 0 0 0 0]", 1e-3, [
        ('".*"', "type kqRWallFunction; value uniform 1e-3;"), ("inlet", f"type fixedValue; value uniform {k_in:.6g};"),
        ("open", "type inletOutlet; inletValue uniform 1e-3; value uniform 1e-3;")])
    out[g + "omega"] = _field("omega", S, "[0 0 -1 0 0 0 0]", 1, [
        ('".*"', "type omegaWallFunction; value uniform 1;"), ("inlet", f"type fixedValue; value uniform {om_in:.6g};"),
        ("open", "type inletOutlet; inletValue uniform 1; value uniform 1;")])
    out[g + "nut"] = _field("nut", S, "[0 2 -1 0 0 0 0]", 0, [
        ('".*"', "type nutkWallFunction; value uniform 0;"), ("inlet", "type calculated; value uniform 0;"), ("open", "type calculated; value uniform 0;")])
    out[g + "alphat"] = _field("alphat", S, "[1 -1 -1 0 0 0 0]", 0, [
        ('".*"', "type compressible::alphatWallFunction; Prt 0.85; value uniform 0;"), ("inlet", "type calculated; value uniform 0;"), ("open", "type calculated; value uniform 0;")])
    for r in regions:
        out[f"0.regions/{r}/T"] = _field("T", S, "[0 0 0 1 0 0 0]", ta, [
            ('".*"', "type zeroGradient;"), coupled(r, "solidThermo"), ("ground", f"type fixedValue; value uniform {ta};")])
        out[f"0.regions/{r}/p"] = _field("p", S, "[1 -1 -2 0 0 0 0]", p0, [('".*"', f"type calculated; value uniform {p0};")])
    return out


def _internal(text):
    m = re.search(r"internalField\s+(nonuniform\s+List<\w+>\s*(\d+)\s*\(|uniform\s+([^;]+);)", text)
    return m


def read_scalar_field(text):
    m = _internal(text)
    if m.group(3) is not None:
        return None
    n = int(m.group(2))
    return [float(v) for v in text[m.end():].split(None, n)[:n]]


def read_vector_field(text):
    m = _internal(text)
    n = int(m.group(2))
    body = text[m.end():]
    nums = re.findall(r"\(([^()]+)\)", body[: body.find("\n)\n") + 1])
    return [tuple(float(v) for v in s.split()) for s in nums[:n]]
