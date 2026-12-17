#!/usr/bin/env python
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
Scipion sqlite and exported CryoSPARC .cs support.

data/scipion_particles.sqlite was written by Scipion (pyworkflow 3.10, scipion-em 3.9)
from the first 10 rows of input_particles.xmd, with the poses converted by the
xmipp3 plugin's matrixFromGeometry.
"""

import os
import shutil
import sqlite3

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from xmipp_metadata.metadata import XmippMetaData


DATA = os.path.join(os.path.abspath(os.path.dirname(__file__)), "data")
SQLITE = os.path.join(DATA, "scipion_particles.sqlite")
XMD = os.path.join(DATA, "input_particles.xmd")
CTF = ["ctfDefocusU", "ctfDefocusV", "ctfDefocusAngle", "ctfVoltage", "ctfSphericalAberration", "ctfQ0"]


def rotations(table):
    return R.from_euler("ZYZ", table[["angleRot", "angleTilt", "anglePsi"]].to_numpy(float), degrees=True).as_matrix()


def test_read_scipion_sqlite(monkeypatch):
    monkeypatch.chdir(DATA)
    md = XmippMetaData(SQLITE)
    xmd = XmippMetaData(XMD)
    ref = xmd.table.iloc[:10]

    assert md.binaries and len(md) == 10
    np.testing.assert_allclose(rotations(md.table), rotations(ref), atol=1e-10)
    np.testing.assert_allclose(md.table[["shiftX", "shiftY"]].to_numpy(float),
                               ref[["shiftX", "shiftY"]].to_numpy(float), atol=1e-10)
    np.testing.assert_allclose(md.table[CTF].to_numpy(float), ref[CTF].to_numpy(float))
    np.testing.assert_array_equal(md.getMetaDataImage([2, 5]), xmd.getMetaDataImage([2, 5]))

    assert md.table["samplingRate"].iloc[0] == 2.5
    assert md.table["image"].iloc[0] == "000001@scaled_particles.stk"
    assert md.table["xcoor"].tolist()[:2] == [100, 101] and md.table["micrograph"].iloc[0] == "mic_3.mrc"
    assert md.table["ref"].tolist()[:2] == [1, 2] and md.table["micrographId"].iloc[0] == 3
    # Extra attributes: _xmipp_<label> as <label>, others under their Scipion name
    assert md.table["zScore"].tolist()[:3] == [0.0, 0.5, 1.0]
    assert md.table["_rlnRandomSubset"].tolist()[:2] == [1, 2]


def test_sqlite_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(DATA)
    md = XmippMetaData(SQLITE)
    md.table["latent_space"] = [f"{i},{i + 1}" for i in range(len(md))]
    out = tmp_path / "hetsiren" / "predicted_latents.sqlite"
    out.parent.mkdir()
    md.write(str(out), updateImagePaths=True)

    monkeypatch.chdir(tmp_path)
    back = XmippMetaData(str(out))
    assert back.binaries
    assert set(back.table.columns) == set(md.table.columns)
    np.testing.assert_allclose(rotations(back.table), rotations(md.table), atol=1e-10)
    for column in ["shiftX", "shiftY", "zScore", "_rlnRandomSubset", "ref", "xcoor"] + CTF:
        np.testing.assert_allclose(back.table[column].to_numpy(float), md.table[column].to_numpy(float), atol=1e-10)
    assert back.table["latent_space"].tolist() == md.table["latent_space"].tolist()

    with sqlite3.connect(str(out)) as conn:
        classes = dict(conn.execute("SELECT label_property, class_name FROM Classes"))
        properties = dict(conn.execute("SELECT key, value FROM Properties"))
    assert classes["self"] == "ParticleFlex" and classes["_transform._matrix"] == "Matrix"
    assert classes["_zFlex"] == "CsvList" and classes["_flexInfo"] == "FlexInfo"
    assert classes["_xmipp_zScore"] == "Float" and "_xmipp_latent_space" not in classes
    assert properties["self"] == "SetOfParticlesFlex" and properties["_size"] == "10"
    assert properties["_alignment"] == "Projection" and properties["_hasCtf"] == "True"
    assert properties["_samplingRate"] == "2.5" and properties["_firstDim"] == "60,60,1"


def test_xmd_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.chdir(DATA)
    md = XmippMetaData(XMD)
    out = str(tmp_path / "particles.sqlite")
    # The stack header has no pixel size
    with pytest.raises(ValueError):
        md.write(out)

    md[:, "samplingRate"] = 2.5
    md.write(out, updateImagePaths=True)
    back = XmippMetaData(out)
    assert back.binaries and len(back) == len(md)
    np.testing.assert_allclose(rotations(back.table), rotations(md.table), atol=1e-10)
    np.testing.assert_allclose(back.table[["shiftX", "shiftY"]].to_numpy(float),
                               md.table[["shiftX", "shiftY"]].to_numpy(float), atol=1e-10)
    assert back.table["zernikeCoefficients"].tolist() == md.table["zernikeCoefficients"].tolist()
    with sqlite3.connect(out) as conn:
        assert dict(conn.execute("SELECT key, value FROM Properties"))["self"] == "SetOfParticles"


def test_exported_cs(tmp_path, monkeypatch):
    # CryoSPARC exports prefix paths with '>': relative to the .cs folder
    export = tmp_path / "exports" / "groups" / "P1_J7_particles"
    (export / "J7" / "extract").mkdir(parents=True)
    shutil.copy(os.path.join(DATA, "scaled_particles.stk"), export / "J7" / "extract" / "particles.stk")

    fields = [("uid", "<u8"), ("blob/path", "S40"), ("blob/idx", "<u4"), ("blob/psize_A", "<f4"),
              ("alignments3D/pose", "<f4", (3,)), ("alignments3D/shift", "<f4", (2,)), ("ctf/defocus_u", "<f4")]
    # Wide header, as in exports with many passthrough fields
    fields += [(f"alignments_class_{k}/class_posterior", "<f4") for k in range(320)]
    data = np.zeros(3, dtype=fields)
    data["blob/path"] = b">J7/extract/particles.stk"
    data["blob/idx"] = [2, 0, 1]
    data["blob/psize_A"] = 1.5
    data["alignments3D/pose"] = [[0.1, 0.2, 0.3]] * 3
    data["alignments3D/shift"] = [[2.0, -1.0]] * 3
    data["ctf/defocus_u"] = 15000.0
    cs_file = export / "P1_J7_particles_exported.cs"
    with open(cs_file, "wb") as f:
        np.save(f, data)

    monkeypatch.chdir(tmp_path)
    md = XmippMetaData(str(cs_file))
    assert md.binaries
    assert md.table["image"].tolist()[0] == "3@J7/extract/particles.stk"
    np.testing.assert_array_equal(md.getMetaDataImage(0), XmippMetaData(XMD).getMetaDataImage(2))
    # CryoSPARC shifts are pixels
    assert md.table["shiftX"].tolist() == [2.0] * 3 and md.table["shiftY"].tolist() == [-1.0] * 3
