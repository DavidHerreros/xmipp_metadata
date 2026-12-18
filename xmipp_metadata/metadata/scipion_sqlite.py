# **************************************************************************
# *
# * Authors:     David Herreros (dherreros@cnb.csic.es)
# *
# * National Centre for Biotechnology (CSIC), Spain
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************

"""
Read and write the sqlite file of a Scipion SetOfParticles.

The layout and the label conversions follow Scipion itself (pyworkflow SqliteFlatDb and
the xmipp3 plugin's particleToRow / rowToParticle): a Properties table with the set
attributes, a Classes table mapping each item attribute to an Objects column, and one
Objects row per particle.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd


# Scipion item attribute -> Xmipp label
SCIPION_TO_XMIPP = {
    "_samplingRate": "samplingRate",
    "_ctfModel._defocusU": "ctfDefocusU",
    "_ctfModel._defocusV": "ctfDefocusV",
    "_ctfModel._defocusAngle": "ctfDefocusAngle",
    "_ctfModel._phaseShift": "ctfPhaseShift",
    "_ctfModel._resolution": "ctfCritMaxFreq",
    "_ctfModel._fitQuality": "ctfCritFitting",
    "_acquisition._magnification": "magnification",
    "_acquisition._voltage": "ctfVoltage",
    "_acquisition._sphericalAberration": "ctfSphericalAberration",
    "_acquisition._amplitudeContrast": "ctfQ0",
    "_coordinate._x": "xcoor",
    "_coordinate._y": "ycoor",
    "_coordinate._micName": "micrograph",
    "_micId": "micrographId",
    "_classId": "ref",
    "_zFlex": "latent_space",
}

# Attributes rebuilt from other columns on write
_DERIVED = ("_index", "_filename", "_transform._matrix", "_ctfModel._defocusRatio", "_coordinate._micId",
            "_flexInfo._progName", "_zRed")

_POSE_COLUMNS = ("angleRot", "angleTilt", "anglePsi", "shiftX", "shiftY", "shiftZ", "flip")

_SQL_TYPES = {"Integer": "INTEGER", "Float": "REAL", "Boolean": "INTEGER"}

_EPS = np.finfo(float).eps * 4.0


def read_scipion_sqlite(file_name):
    """
    Read a Scipion set of particles into a table with Xmipp labels.

    Attributes with no Xmipp counterpart are kept: _xmipp_<label> ones as <label>, the
    rest under their Scipion name, so a later write can restore them.

        :returns: (table, info) where info holds what write_scipion_sqlite needs to
                  rebuild the set (properties, item class and kept attributes)
    """
    if not os.path.isfile(file_name):
        raise FileNotFoundError(file_name)

    with closing(sqlite3.connect(file_name)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"Classes", "Objects"} <= tables:
            raise ValueError(f"{file_name} is not a Scipion set (no Classes/Objects tables)")
        classes = conn.execute("SELECT label_property, column_name, class_name FROM Classes ORDER BY id").fetchall()
        properties = dict(conn.execute("SELECT key, value FROM Properties")) if "Properties" in tables else {}
        objects = pd.read_sql_query("SELECT * FROM Objects ORDER BY id", conn)

    item_class, attr_classes = "Particle", {}
    for label, column, class_name in classes:
        if label == "self":
            item_class = class_name
        else:
            attr_classes[label] = class_name
            objects = objects.rename(columns={column: label})

    if "_filename" not in objects.columns:
        raise ValueError(f"{file_name} holds {item_class} items, not images")

    table = pd.DataFrame({"itemId": objects["id"].to_numpy(),
                          "enabled": np.where(objects["enabled"].fillna(1).to_numpy() > 0, 1, -1)})
    index = objects["_index"].fillna(0).astype(int) if "_index" in objects.columns else np.zeros(len(objects), int)
    table["image"] = [f"{i:06d}@{f}" if i > 0 else f for i, f in zip(index, objects["_filename"].astype(str))]

    for label, column in SCIPION_TO_XMIPP.items():
        if label in objects.columns:
            table[column] = objects[label].to_numpy()

    # Images may carry no acquisition of their own; the set always does
    for label in ("_samplingRate", "_acquisition._voltage", "_acquisition._sphericalAberration",
                  "_acquisition._amplitudeContrast"):
        column = SCIPION_TO_XMIPP[label]
        if column not in table.columns and properties.get(label) not in (None, ""):
            table[column] = float(properties[label])

    alignment = properties.get("_alignment", "None")
    if "_transform._matrix" in objects.columns and alignment in ("2D", "3D", "Projection"):
        for column, values in _matrices_to_xmipp(_parse_matrices(objects["_transform._matrix"]), alignment).items():
            table[column] = values

    # Everything else is kept, so writing the set back does not lose it
    parents = {label.rsplit(".", 1)[0] for label in attr_classes if "." in label}
    if "_micId" not in objects.columns and "_coordinate._micId" in objects.columns:
        table["micrographId"] = objects["_coordinate._micId"].to_numpy()
    kept = {}
    for label in objects.columns:
        if label not in attr_classes or label in parents or label in SCIPION_TO_XMIPP or label in _DERIVED:
            continue
        name = label.rsplit(".", 1)[-1]
        column = name[len("_xmipp_"):] if name.startswith("_xmipp_") else label
        kept[label if column in table.columns or column in kept else column] = label
    table = pd.concat([table, pd.DataFrame({c: objects[l].to_numpy() for c, l in kept.items()})], axis=1)

    info = {"properties": properties, "item_class": item_class, "classes": attr_classes, "kept": kept}
    return table, info


def write_scipion_sqlite(table, file_name, info=None, sampling_rate=None, dimensions=None, overwrite=True):
    """
    Write a table with Xmipp labels as a Scipion SetOfParticles sqlite file.

        :param info (dict - Optional) --> What read_scipion_sqlite returned when the
            table was read from a Scipion set; restores its properties and attributes
        :param sampling_rate (float - Optional) --> Used when the table has no pixel size
        :param dimensions (tuple - Optional) --> (x, y, z) of the images, stored as the
            set's _firstDim
    """
    info = info or {}
    source = info.get("properties", {})
    classes = info.get("classes", {})
    kept = info.get("kept", {})
    n = len(table)

    if os.path.exists(file_name):
        if not overwrite:
            raise FileExistsError(file_name)
        os.remove(file_name)

    attrs = {}

    def add(label, class_name, values=None):
        attrs[label] = (class_name, values)

    def column(name):
        return table[name] if name in table.columns else None

    index, filename = zip(*[_split_location(str(image)) for image in table["image"]]) if n else ((), ())
    add("_index", "Integer", list(index))
    add("_filename", "String", list(filename))

    sr = None
    for name in ("samplingRate", "rlnImagePixelSize"):
        if name in table.columns and pd.to_numeric(table[name], errors="coerce").notna().all():
            sr = pd.to_numeric(table[name])
            break
    if sr is None:
        value = source.get("_samplingRate") or sampling_rate
        if value is None:
            raise ValueError("the pixel size is unknown (no samplingRate column and none in the image "
                             "header): set md[:, 'samplingRate'] in Angstrom/px before writing")
        sr = pd.Series(np.full(n, float(value)))
    add("_samplingRate", "Float", _floats(sr))

    defocus_u = column("ctfDefocusU")
    has_ctf = defocus_u is not None and bool((pd.to_numeric(defocus_u, errors="coerce").fillna(0) != 0).any())
    if has_ctf:
        defocus_u = pd.to_numeric(defocus_u)
        defocus_v = pd.to_numeric(column("ctfDefocusV")) if "ctfDefocusV" in table.columns else defocus_u
        add("_ctfModel", "CTFModel")
        add("_ctfModel._defocusU", "Float", _floats(defocus_u))
        add("_ctfModel._defocusV", "Float", _floats(defocus_v))
        add("_ctfModel._defocusAngle", "Float", _floats(column("ctfDefocusAngle") if "ctfDefocusAngle" in table.columns
                                                         else pd.Series(np.zeros(n))))
        add("_ctfModel._defocusRatio", "Float", _floats(defocus_u / defocus_v.replace(0, np.nan)))
        for label in ("_ctfModel._phaseShift", "_ctfModel._resolution", "_ctfModel._fitQuality"):
            if SCIPION_TO_XMIPP[label] in table.columns:
                add(label, "Float", _floats(table[SCIPION_TO_XMIPP[label]]))

    for label in ("_acquisition._magnification", "_acquisition._voltage",
                  "_acquisition._sphericalAberration", "_acquisition._amplitudeContrast"):
        if SCIPION_TO_XMIPP[label] in table.columns:
            attrs.setdefault("_acquisition", ("Acquisition", None))
            add(label, "Float", _floats(table[SCIPION_TO_XMIPP[label]]))

    pose = {name: pd.to_numeric(table[name], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
            for name in _POSE_COLUMNS if name in table.columns}
    alignment = "3D" if source.get("_alignment") == "3D" else "Projection"
    if not any(np.any(values != 0) for values in pose.values()):
        alignment = source.get("_alignment", "None") if "_transform._matrix" in classes else "None"
    add("_transform", "Transform")
    add("_transform._matrix", "Matrix", [json.dumps(m) for m in _xmipp_to_matrices(pose, n, alignment).tolist()])

    if "xcoor" in table.columns and "ycoor" in table.columns:
        add("_coordinate", "Coordinate")
        add("_coordinate._x", "Integer", _ints(table["xcoor"]))
        add("_coordinate._y", "Integer", _ints(table["ycoor"]))
        if "micrographId" in table.columns:
            add("_coordinate._micId", "Integer", _ints(table["micrographId"]))
        if "micrograph" in table.columns:
            add("_coordinate._micName", "String", _strings(table["micrograph"]))
    if "micrographId" in table.columns:
        add("_micId", "Integer", _ints(table["micrographId"]))
    if "ref" in table.columns:
        add("_classId", "Integer", _ints(table["ref"]))

    # Latents make a SetOfParticlesFlex, as Scipion's flexibility protocols write it
    flex = "latent_space" in table.columns
    prog_name = source.get("_flexInfo._progName") or ""
    if flex:
        add("_flexInfo", "FlexInfo")
        add("_flexInfo._progName", "String", [prog_name] * n)
        add("_zFlex", "CsvList", _column_values(table["latent_space"]))
        # A reduction of the input latents would not match these
        add("_zRed", "CsvList", [""] * n)

    handled = set(SCIPION_TO_XMIPP.values()) | set(_POSE_COLUMNS) | {
        "image", "itemId", "enabled", "rlnImagePixelSize"}
    for name in table.columns:
        if name in handled:
            continue
        label = kept.get(name, name if name.startswith("_") else f"_xmipp_{name}")
        if label in attrs:
            continue
        parts = label.split(".")
        for depth in range(1, len(parts)):
            parent = ".".join(parts[:depth])
            if parent not in attrs:
                add(parent, classes.get(parent, "Object"))
        values = table[name]
        add(label, classes.get(label, _class_of(values)), _column_values(values))

    ids = pd.to_numeric(column("itemId"), errors="coerce") if "itemId" in table.columns else None
    if ids is None or ids.isna().any() or (ids <= 0).any() or not ids.is_unique:
        ids = np.arange(1, n + 1)
    enabled = (pd.to_numeric(table["enabled"], errors="coerce").fillna(1) > 0).astype(int).tolist() \
        if "enabled" in table.columns else [1] * n

    first = {label: values[0] for label, (_, values) in attrs.items() if values is not None and n}
    properties = {
        "self": "SetOfParticles", "_size": None, "_streamState": "2", "_mapperPath": None,
        "_samplingRate": None, "_hasCtf": None, "_alignment": None,
        "_isPhaseFlipped": "False", "_isAmplitudeCorrected": "False", "_acquisition": None,
        "_acquisition._magnification": None, "_acquisition._voltage": None,
        "_acquisition._sphericalAberration": None, "_acquisition._amplitudeContrast": None,
        "_acquisition._doseInitial": None, "_acquisition._dosePerFrame": None,
        "_firstDim": "", "_isSubParticles": "False",
    }
    properties.update(source)
    properties.update({"_size": n, "_mapperPath": f"{file_name}, ", "_hasCtf": has_ctf,
                       "_alignment": alignment, "_samplingRate": first.get("_samplingRate")})
    for label in ("_acquisition._magnification", "_acquisition._voltage",
                  "_acquisition._sphericalAberration", "_acquisition._amplitudeContrast"):
        if label in first:
            properties[label] = first[label]
    if dimensions is not None:
        properties["_firstDim"] = ",".join(str(int(d)) for d in dimensions)
    if flex:
        properties.update({"self": "SetOfParticlesFlex", "_flexInfo": None, "_flexInfo._progName": prog_name})

    creation = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    columns = list(attrs.items())
    with closing(sqlite3.connect(file_name)) as conn:
        conn.execute("PRAGMA user_version=1")
        conn.execute("CREATE TABLE Properties (key TEXT UNIQUE, value TEXT DEFAULT NULL)")
        conn.execute("CREATE TABLE Classes (id INTEGER PRIMARY KEY AUTOINCREMENT, label_property TEXT UNIQUE, "
                     "column_name TEXT UNIQUE, class_name TEXT DEFAULT NULL)")
        conn.execute("INSERT INTO Classes (label_property, column_name, class_name) VALUES ('self', 'c00', ?)",
                     ("ParticleFlex" if flex else info.get("item_class", "Particle"),))
        conn.executemany("INSERT INTO Classes (label_property, column_name, class_name) VALUES (?, ?, ?)",
                         [(label, "c%02d" % c, class_name) for c, (label, (class_name, _)) in enumerate(columns, 1)])
        definitions = "".join(",c%02d %s DEFAULT NULL" % (c, _SQL_TYPES.get(class_name, "TEXT"))
                              for c, (_, (class_name, _)) in enumerate(columns, 1))
        conn.execute("CREATE TABLE Objects (id INTEGER PRIMARY KEY, enabled INTEGER DEFAULT 1, "
                     "label TEXT DEFAULT NULL, comment TEXT DEFAULT NULL, creation DATE" + definitions + ")")
        values = [v if v is not None else [None] * n for _, (_, v) in columns]
        conn.executemany("INSERT INTO Objects VALUES (?,?,?,?,?" + ",?" * len(columns) + ")",
                         zip([int(i) for i in ids], enabled, [""] * n, [""] * n, [creation] * n, *values))
        conn.executemany("INSERT INTO Properties (key, value) VALUES (?, ?)",
                         [(k, None if v is None else str(v)) for k, v in properties.items()])
        conn.commit()


def _split_location(image):
    if "@" in image:
        index, path = image.split("@", 1)
        return int(index), path
    return 0, image


def _floats(values):
    return pd.to_numeric(pd.Series(values), errors="coerce").astype(np.float64).tolist()


def _ints(values):
    return [None if v != v else int(round(v)) for v in _floats(values)]


def _strings(values):
    return [None if v is None or (isinstance(v, float) and v != v) else str(v) for v in values]


def _class_of(values):
    if pd.api.types.is_bool_dtype(values):
        return "Boolean"
    if pd.api.types.is_integer_dtype(values):
        return "Integer"
    if pd.api.types.is_float_dtype(values):
        return "Float"
    return "String"


def _column_values(values):
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_integer_dtype(values):
        return [int(v) for v in values]
    if pd.api.types.is_float_dtype(values):
        return _floats(values)
    # Vectors are stored the way Scipion's CsvList does
    return _strings([",".join(str(x) for x in v) if isinstance(v, (list, tuple, np.ndarray)) else v
                     for v in values])


def _parse_matrices(values):
    identity = json.dumps(np.eye(4).tolist())
    text = " ".join(v if isinstance(v, str) and v else identity for v in values)
    return np.array(text.translate(str.maketrans("[],", "   ")).split(), dtype=np.float64).reshape(-1, 4, 4)


def _euler_szyz(M):
    """Vectorised euler_from_matrix(M, 'szyz') of Scipion's transformations module."""
    sy = np.hypot(M[:, 2, 1], M[:, 2, 0])
    regular = sy > _EPS
    ax = np.where(regular, np.arctan2(M[:, 2, 1], M[:, 2, 0]), np.arctan2(-M[:, 1, 0], M[:, 1, 1]))
    ay = np.arctan2(sy, M[:, 2, 2])
    az = np.where(regular, np.arctan2(M[:, 1, 2], -M[:, 0, 2]), 0.0)
    return -ax, -ay, -az


def _euler_matrix_szyz(ai, aj, ak):
    """Vectorised euler_matrix(ai, aj, ak, 'szyz') of Scipion's transformations module."""
    si, sj, sk = np.sin(-ai), np.sin(-aj), np.sin(-ak)
    ci, cj, ck = np.cos(-ai), np.cos(-aj), np.cos(-ak)
    cc, cs, sc, ss = ci * ck, ci * sk, si * ck, si * sk
    M = np.tile(np.eye(4), (len(ai), 1, 1))
    M[:, 2, 2], M[:, 2, 1], M[:, 2, 0] = cj, sj * si, sj * ci
    M[:, 1, 2], M[:, 1, 1], M[:, 1, 0] = sj * sk, -cj * ss + cc, -cj * cs - sc
    M[:, 0, 2], M[:, 0, 1], M[:, 0, 0] = -sj * ck, cj * sc + cs, cj * cc - ss
    return M


def _matrices_to_xmipp(M, alignment):
    """Scipion transforms to Xmipp angles and shifts (xmipp3 alignmentToRow)."""
    M = M.copy()
    flip = np.zeros(len(M), dtype=bool)
    if alignment == "2D":
        flip = np.linalg.det(M[:, :2, :2]) < 0
        M[flip, 0, :2] *= -1.0
        M[flip, 2, 2] = 1.0
    elif alignment == "3D":
        flip = np.linalg.det(M[:, :3, :3]) < 0
        M[flip, 0, :4] *= -1.0
        M[flip, 3, 3] = 1.0

    if alignment == "Projection":
        M = np.linalg.inv(M)
        shifts = -M[:, :3, 3]
    else:
        shifts = M[:, :3, 3]
    rot, tilt, psi = (-np.rad2deg(a) for a in _euler_szyz(M))

    values = {"shiftX": shifts[:, 0], "shiftY": shifts[:, 1], "flip": flip.astype(int)}
    if alignment == "2D":
        values["anglePsi"] = rot + psi
    else:
        values.update({"angleRot": rot, "angleTilt": tilt, "anglePsi": psi, "shiftZ": shifts[:, 2]})
    return values


def _xmipp_to_matrices(pose, n, alignment):
    """Xmipp angles and shifts to Scipion transforms (xmipp3 rowToAlignment)."""
    zeros = np.zeros(n)
    rot, tilt, psi = (pose.get(name, zeros).copy() for name in ("angleRot", "angleTilt", "anglePsi"))
    shifts = np.stack([pose.get(name, zeros) for name in ("shiftX", "shiftY", "shiftZ")], axis=1)
    flip = pose.get("flip", zeros) != 0
    tilt[flip] += 180.0
    psi[flip] *= -1.0
    shifts[flip, 0] *= -1.0

    M = _euler_matrix_szyz(*(-np.deg2rad(a) for a in (rot, tilt, psi)))
    if alignment == "3D":
        M[:, :3, 3] = shifts
        M[flip, 0, :3] *= -1.0
        M[flip, 3, 3] *= -1.0
    else:
        M[:, :3, 3] = -shifts
        M = np.linalg.inv(M)
    return M
