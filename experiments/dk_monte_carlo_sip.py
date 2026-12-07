#!/usr/bin/env python3
"""Standalone 1D SIPDG Dean--Kawasaki Monte Carlo experiment.

Usage: python3 dk_monte_carlo_sip.py NX

Edit the fixed numerical parameters and observables below. No experiment
files are created: all results are printed (e.g. into the SLURM .out log).

Uses one MPI rank per process and multiprocessing for independent samples.
Observable dot products use rank-local NumPy arrays and are NOT suitable
for distributing a single FE solve over multiple MPI ranks.

DG(p) density; SIPDG drift and DG(p-1) discrete-gradient DK noise.
L2-projected initial density; cut indicators use exact subcell integration.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from dataclasses import dataclass
from time import perf_counter

# Prevent oversubscription: each worker independently runs a serial FE solve.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

# Keep Firedrake before any OpenSSL-loading imports (e.g. hashlib), to avoid
# potential HPC shared-library conflicts. No SciPy or project imports needed.
from firedrake import (
    Function, FunctionSpace, VectorFunctionSpace, TensorFunctionSpace,
    PeriodicIntervalMesh, SpatialCoordinate, TrialFunction, TestFunction,
    FacetNormal, FiniteElement, JacobianDeterminant, CellSize,
    sin, cos, grad, inner, avg, jump, dx, dS, assemble,
    conditional, And, pi,
)
from firedrake.petsc import PETSc
from pyop2 import op2
from ufl.geometry import QuadratureWeight


# ------------------------- Fixed problem parameters -------------------------
LENGTH = 2.0 * np.pi
DEGREE = 1                # 1 or 2
SIP_PENALTY = 10.0        # Same penalty as the original SIPDG experiment
DT = 2.5e-4
T_FINAL = 0.1
KAPPA = 0.01
NUM_PARTICLES = 500_000
REALISATIONS = 1_000_000
SEED = 123
VARIANT = "equispaced"
NOISE_QUADRATURE_DEGREE = None
OBSERVABLE_QUADRATURE_DEGREE = 16


def initial_density(x):
    """Positive, normalised periodic initial density."""
    return (1 + 0.35*sin(2*x + 0.4) + 0.25*cos(3*x - 0.7)) / LENGTH


@dataclass(frozen=True)
class Observable:
    name: str
    expression: object
    particle_reference: float | None = None


# Particle references from the kappa=0.01 campaign (N=500000, T=0.1).
OBSERVABLES = (
    # Fourier controls
    Observable(name='obs_sin_01', expression=lambda x: sin(1*x), particle_reference=0.0010669447492900885),
    Observable(name='obs_cos_01', expression=lambda x: cos(1*x), particle_reference=0.00093105658337677699),
    Observable(name='obs_sin_02', expression=lambda x: sin(2*x), particle_reference=0.0039840425814514635),
    Observable(name='obs_cos_02', expression=lambda x: cos(2*x), particle_reference=0.0039840425814878788),
    Observable(name='obs_sin_03', expression=lambda x: sin(3*x), particle_reference=0.0089194838208764282),
    Observable(name='obs_cos_03', expression=lambda x: cos(3*x), particle_reference=0.0089194838208229155),
    Observable(name='obs_sin_04', expression=lambda x: sin(4*x), particle_reference=0.015746708960474143),
    Observable(name='obs_cos_04', expression=lambda x: cos(4*x), particle_reference=0.015746708960328148),

    # Two-mode mixtures 1+2
    Observable(name='obs_mix_01_02_p2_w4', expression=lambda x: sin(1*x + 1.1) + 1.2*cos(2*x + -0.4), particle_reference=0.0059789633309275114),
    Observable(name='obs_mix_01_02_p2_w5', expression=lambda x: sin(1*x + 1.1) + 1.6*cos(2*x + -0.4), particle_reference=0.010245375757885089),
    Observable(name='obs_mix_01_02_p2_w3', expression=lambda x: sin(1*x + 1.1) + 1.0*cos(2*x + -0.4), particle_reference=0.0043238422272255939),
    Observable(name='obs_mix_01_02_p2_w6', expression=lambda x: sin(1*x + 1.1) + 2.0*cos(2*x + -0.4), particle_reference=0.015786681810914693),
    Observable(name='obs_mix_01_02_p4_w5', expression=lambda x: sin(1*x + 1.2) + 1.6*cos(2*x + 0.2), particle_reference=0.010353748407141872),
    Observable(name='obs_mix_01_02_p2_w2', expression=lambda x: sin(1*x + 1.1) + 0.8*cos(2*x + -0.4), particle_reference=0.0029874445300415164),
    Observable(name='obs_mix_01_02_p4_w4', expression=lambda x: sin(1*x + 1.2) + 1.2*cos(2*x + 0.2), particle_reference=0.0060630584302399093),
    Observable(name='obs_mix_01_02_p4_w6', expression=lambda x: sin(1*x + 1.2) + 2.0*cos(2*x + 0.2), particle_reference=0.015919332010122744),
    Observable(name='obs_mix_01_02_p5_w6', expression=lambda x: sin(1*x + 0.2) + 2.0*cos(2*x + 1.0), particle_reference=0.015995471248411164),
    Observable(name='obs_mix_01_02_p5_w5', expression=lambda x: sin(1*x + 0.2) + 1.6*cos(2*x + 1.0), particle_reference=0.010446389879852358),
    Observable(name='obs_mix_01_02_p4_w3', expression=lambda x: sin(1*x + 1.2) + 1.0*cos(2*x + 0.2), particle_reference=0.0043957985515676867),
    Observable(name='obs_mix_01_02_p3_w5', expression=lambda x: sin(1*x + 0.7) + 1.6*cos(2*x + 0.9), particle_reference=0.010458930141162837),

    # Two-mode mixtures 1+3
    Observable(name='obs_mix_01_03_p3_w6', expression=lambda x: sin(1*x + 0.7) + 2.0*cos(3*x + 0.9), particle_reference=0.034486333406154923),
    Observable(name='obs_mix_01_03_p3_w5', expression=lambda x: sin(1*x + 0.7) + 1.6*cos(3*x + 0.9), particle_reference=0.022051033945499343),
    Observable(name='obs_mix_01_03_p3_w4', expression=lambda x: sin(1*x + 0.7) + 1.2*cos(3*x + 0.9), particle_reference=0.012469969307535189),
    Observable(name='obs_mix_01_03_p5_w6', expression=lambda x: sin(1*x + 0.2) + 2.0*cos(3*x + 1.0), particle_reference=0.03475619729998769),
    Observable(name='obs_mix_01_03_p0_w6', expression=lambda x: sin(1*x + 0.0) + 2.0*cos(3*x + 0.0), particle_reference=0.03482414138250256),
    Observable(name='obs_mix_01_03_p5_w5', expression=lambda x: sin(1*x + 0.2) + 1.6*cos(3*x + 1.0), particle_reference=0.02229628832787145),
    Observable(name='obs_mix_01_03_p0_w5', expression=lambda x: sin(1*x + 0.0) + 1.6*cos(3*x + 0.0), particle_reference=0.022364232410533313),
    Observable(name='obs_mix_01_03_p3_w3', expression=lambda x: sin(1*x + 0.7) + 1.0*cos(3*x + 0.9), particle_reference=0.0087497750470628688),
    Observable(name='obs_mix_01_03_p5_w4', expression=lambda x: sin(1*x + 0.2) + 1.2*cos(3*x + 1.0), particle_reference=0.012690614178447746),
    Observable(name='obs_mix_01_03_p1_w6', expression=lambda x: sin(1*x + 0.3) + 2.0*cos(3*x + -0.4), particle_reference=0.035696364261883495),
    Observable(name='obs_mix_01_03_p0_w4', expression=lambda x: sin(1*x + 0.0) + 1.2*cos(3*x + 0.0), particle_reference=0.012758558261227293),
    Observable(name='obs_mix_01_03_p4_w6', expression=lambda x: sin(1*x + 1.2) + 2.0*cos(3*x + 0.2), particle_reference=0.036163843800256501),

    # Two-mode mixtures 1+4
    Observable(name='obs_mix_01_04_p5_w5', expression=lambda x: sin(1*x + 0.2) + 1.6*cos(4*x + 1.0), particle_reference=0.039735193042343075),
    Observable(name='obs_mix_01_04_p5_w6', expression=lambda x: sin(1*x + 0.2) + 2.0*cos(4*x + 1.0), particle_reference=0.062016608304649168),
    Observable(name='obs_mix_01_04_p5_w4', expression=lambda x: sin(1*x + 0.2) + 1.2*cos(4*x + 1.0), particle_reference=0.022492724647359186),
    Observable(name='obs_mix_01_04_p3_w6', expression=lambda x: sin(1*x + 0.7) + 2.0*cos(4*x + 0.9), particle_reference=0.062292596917572052),
    Observable(name='obs_mix_01_04_p3_w5', expression=lambda x: sin(1*x + 0.7) + 1.6*cos(4*x + 0.9), particle_reference=0.039926620665386103),
    Observable(name='obs_mix_01_04_p3_w4', expression=lambda x: sin(1*x + 0.7) + 1.2*cos(4*x + 0.9), particle_reference=0.022599591280515918),
    Observable(name='obs_mix_01_04_p5_w3', expression=lambda x: sin(1*x + 0.2) + 1.0*cos(4*x + 1.0), particle_reference=0.015761095525112512),
    Observable(name='obs_mix_01_04_p3_w3', expression=lambda x: sin(1*x + 0.7) + 1.0*cos(4*x + 0.9), particle_reference=0.015825681663323876),
    Observable(name='obs_mix_01_04_p0_w6', expression=lambda x: sin(1*x + 0.0) + 2.0*cos(4*x + 0.0), particle_reference=0.062781983081950266),
    Observable(name='obs_mix_01_04_p0_w5', expression=lambda x: sin(1*x + 0.0) + 1.6*cos(4*x + 0.0), particle_reference=0.040361081680808431),
    Observable(name='obs_mix_01_04_p3_w2', expression=lambda x: sin(1*x + 0.7) + 0.8*cos(4*x + 0.9), particle_reference=0.010311508762960941),
    Observable(name='obs_mix_01_04_p5_w2', expression=lambda x: sin(1*x + 0.2) + 0.8*cos(4*x + 1.0), particle_reference=0.010289203119695944),

    # Two-mode mixtures 2+3
    Observable(name='obs_paper_smooth', expression=lambda x: sin(2*x + 1.1) + 0.8*cos(3*x + -0.4), particle_reference=0.0096925122267266239),
    Observable(name='obs_mix_02_03_p1_w6', expression=lambda x: sin(2*x + 0.3) + 2.0*cos(3*x + -0.4), particle_reference=0.039661977864376308),
    Observable(name='obs_mix_02_03_p0_w6', expression=lambda x: sin(2*x + 0.0) + 2.0*cos(3*x + 0.0), particle_reference=0.039661977864520193),
    Observable(name='obs_mix_02_03_p2_w6', expression=lambda x: sin(2*x + 1.1) + 2.0*cos(3*x + -0.4), particle_reference=0.039661977864503317),
    Observable(name='obs_mix_02_03_p4_w6', expression=lambda x: sin(2*x + 1.2) + 2.0*cos(3*x + 0.2), particle_reference=0.039661977864910103),
    Observable(name='obs_mix_02_03_p5_w6', expression=lambda x: sin(2*x + 0.2) + 2.0*cos(3*x + 1.0), particle_reference=0.039661977865090847),
    Observable(name='obs_mix_02_03_p3_w6', expression=lambda x: sin(2*x + 0.7) + 2.0*cos(3*x + 0.9), particle_reference=0.039661977865192988),
    Observable(name='obs_mix_02_03_p1_w5', expression=lambda x: sin(2*x + 0.3) + 1.6*cos(3*x + -0.4), particle_reference=0.026817921162485714),
    Observable(name='obs_mix_02_03_p0_w5', expression=lambda x: sin(2*x + 0.0) + 1.6*cos(3*x + 0.0), particle_reference=0.026817921162579861),
    Observable(name='obs_mix_02_03_p2_w5', expression=lambda x: sin(2*x + 1.1) + 1.6*cos(3*x + -0.4), particle_reference=0.026817921162592073),
    Observable(name='obs_mix_02_03_p4_w5', expression=lambda x: sin(2*x + 1.2) + 1.6*cos(3*x + 0.2), particle_reference=0.026817921162880509),
    Observable(name='obs_mix_02_03_p5_w5', expression=lambda x: sin(2*x + 0.2) + 1.6*cos(3*x + 1.0), particle_reference=0.02681792116297621),

    # Two-mode mixtures 2+4
    Observable(name='obs_mix_02_04_p3_w6', expression=lambda x: sin(2*x + 0.7) + 2.0*cos(4*x + 0.9), particle_reference=0.06154791462967335),
    Observable(name='obs_mix_02_04_p0_w6', expression=lambda x: sin(2*x + 0.0) + 2.0*cos(4*x + 0.0), particle_reference=0.061874407902406059),
    Observable(name='obs_mix_02_04_p5_w6', expression=lambda x: sin(2*x + 0.2) + 2.0*cos(4*x + 1.0), particle_reference=0.061874407902648976),
    Observable(name='obs_mix_02_04_p3_w5', expression=lambda x: sin(2*x + 0.7) + 1.6*cos(4*x + 0.9), particle_reference=0.039957246485398112),
    Observable(name='obs_mix_02_04_p0_w5', expression=lambda x: sin(2*x + 0.0) + 1.6*cos(4*x + 0.0), particle_reference=0.040218441103605063),
    Observable(name='obs_mix_02_04_p5_w5', expression=lambda x: sin(2*x + 0.2) + 1.6*cos(4*x + 1.0), particle_reference=0.040218441103766045),
    Observable(name='obs_mix_02_04_p3_w4', expression=lambda x: sin(2*x + 0.7) + 1.2*cos(4*x + 0.9), particle_reference=0.023405525208439082),
    Observable(name='obs_mix_02_04_p0_w4', expression=lambda x: sin(2*x + 0.0) + 1.2*cos(4*x + 0.0), particle_reference=0.023601421172109616),
    Observable(name='obs_mix_02_04_p5_w4', expression=lambda x: sin(2*x + 0.2) + 1.2*cos(4*x + 1.0), particle_reference=0.023601421172205095),
    Observable(name='obs_mix_02_04_p1_w6', expression=lambda x: sin(2*x + 0.3) + 2.0*cos(4*x + -0.4), particle_reference=0.064461012869992729),
    Observable(name='obs_mix_02_04_p1_w5', expression=lambda x: sin(2*x + 0.3) + 1.6*cos(4*x + -0.4), particle_reference=0.042287725077631899),
    Observable(name='obs_mix_02_04_p3_w3', expression=lambda x: sin(2*x + 0.7) + 1.0*cos(4*x + 0.9), particle_reference=0.017019269645202728),

    # Two-mode mixtures 3+4
    Observable(name='obs_mix_03_04_p4_w6', expression=lambda x: sin(3*x + 1.2) + 2.0*cos(4*x + 0.2), particle_reference=0.071906319661774187),
    Observable(name='obs_mix_03_04_p3_w6', expression=lambda x: sin(3*x + 0.7) + 2.0*cos(4*x + 0.9), particle_reference=0.071906319661963813),
    Observable(name='obs_mix_03_04_p5_w6', expression=lambda x: sin(3*x + 0.2) + 2.0*cos(4*x + 1.0), particle_reference=0.071906319662095708),
    Observable(name='obs_mix_03_04_p2_w6', expression=lambda x: sin(3*x + 1.1) + 2.0*cos(4*x + -0.4), particle_reference=0.071906319662186302),
    Observable(name='obs_mix_03_04_p0_w6', expression=lambda x: sin(3*x + 0.0) + 2.0*cos(4*x + 0.0), particle_reference=0.071906319662200957),
    Observable(name='obs_mix_03_04_p1_w6', expression=lambda x: sin(3*x + 0.3) + 2.0*cos(4*x + -0.4), particle_reference=0.07190631966245542),
    Observable(name='obs_mix_03_04_p4_w5', expression=lambda x: sin(3*x + 1.2) + 1.6*cos(4*x + 0.2), particle_reference=0.049231058758978152),
    Observable(name='obs_mix_03_04_p3_w5', expression=lambda x: sin(3*x + 0.7) + 1.6*cos(4*x + 0.9), particle_reference=0.049231058759099167),
    Observable(name='obs_mix_03_04_p5_w5', expression=lambda x: sin(3*x + 0.2) + 1.6*cos(4*x + 1.0), particle_reference=0.04923105875920375),
    Observable(name='obs_mix_03_04_p2_w5', expression=lambda x: sin(3*x + 1.1) + 1.6*cos(4*x + -0.4), particle_reference=0.049231058759254154),
    Observable(name='obs_mix_03_04_p0_w5', expression=lambda x: sin(3*x + 0.0) + 1.6*cos(4*x + 0.0), particle_reference=0.049231058759326318),
    Observable(name='obs_mix_03_04_p1_w5', expression=lambda x: sin(3*x + 0.3) + 1.6*cos(4*x + -0.4), particle_reference=0.049231058759480639),

    # Three-mode mixtures
    Observable(name='obs_triple_123_p1_w2_minus', expression=lambda x: sin(1*x + 1.1) + 0.6*cos(2*x + 0.2) - 0.8*sin(3*x + -0.5), particle_reference=0.006942443252389463),
    Observable(name='obs_triple_123_p1_w0_minus', expression=lambda x: sin(1*x + 1.1) + 0.5*cos(2*x + 0.2) - 0.5*sin(3*x + -0.5), particle_reference=0.0033551787532793975),
    Observable(name='obs_triple_123_p2_w2_minus', expression=lambda x: sin(1*x + 0.2) + 0.6*cos(2*x + 0.9) - 0.8*sin(3*x + 0.4), particle_reference=0.0076858907074197624),
    Observable(name='obs_triple_123_p0_w2_plus', expression=lambda x: sin(1*x + 0.3) + 0.6*cos(2*x + -0.4) + 0.8*sin(3*x + 0.8), particle_reference=0.0078555761777454602),
    Observable(name='obs_triple_123_p2_w2_plus', expression=lambda x: sin(1*x + 0.2) + 0.6*cos(2*x + 0.9) + 0.8*sin(3*x + 0.4), particle_reference=0.0080173274870991573),
    Observable(name='obs_triple_123_p0_w2_minus', expression=lambda x: sin(1*x + 0.3) + 0.6*cos(2*x + -0.4) - 0.8*sin(3*x + 0.8), particle_reference=0.0080221266262543445),
    Observable(name='obs_triple_124_p1_w2_minus', expression=lambda x: sin(1*x + 1.1) + 0.6*cos(2*x + 0.2) - 0.8*sin(4*x + -0.5), particle_reference=0.010977116206880133),
    Observable(name='obs_triple_124_p2_w2_minus', expression=lambda x: sin(1*x + 0.2) + 0.6*cos(2*x + 0.9) - 0.8*sin(4*x + 0.4), particle_reference=0.010904679618561341),
    Observable(name='obs_triple_124_p0_w2_minus', expression=lambda x: sin(1*x + 0.3) + 0.6*cos(2*x + -0.4) - 0.8*sin(4*x + 0.8), particle_reference=0.011096918305518066),
    Observable(name='obs_triple_124_p1_w0_minus', expression=lambda x: sin(1*x + 1.1) + 0.5*cos(2*x + 0.2) - 0.5*sin(4*x + -0.5), particle_reference=0.0049155122177372279),
    Observable(name='obs_triple_124_p2_w0_minus', expression=lambda x: sin(1*x + 0.2) + 0.5*cos(2*x + 0.9) - 0.5*sin(4*x + 0.4), particle_reference=0.0049531920341736591),
    Observable(name='obs_triple_124_p0_w0_minus', expression=lambda x: sin(1*x + 0.3) + 0.5*cos(2*x + -0.4) - 0.5*sin(4*x + 0.8), particle_reference=0.0050961277740795285),
    Observable(name='obs_triple_134_p2_w2_minus', expression=lambda x: sin(1*x + 0.2) + 0.6*cos(3*x + 0.9) - 0.8*sin(4*x + 0.4), particle_reference=0.013199377635513931),
    Observable(name='obs_triple_134_p1_w2_minus', expression=lambda x: sin(1*x + 1.1) + 0.6*cos(3*x + 0.2) - 0.8*sin(4*x + -0.5), particle_reference=0.013459780375027042),
    Observable(name='obs_triple_134_p2_w3_minus', expression=lambda x: sin(1*x + 0.2) + 1.0*cos(3*x + 0.9) - 0.5*sin(4*x + 0.4), particle_reference=0.012552262637182676),
    Observable(name='obs_triple_134_p0_w2_minus', expression=lambda x: sin(1*x + 0.3) + 0.6*cos(3*x + -0.4) - 0.8*sin(4*x + 0.8), particle_reference=0.013683330139284244),
    Observable(name='obs_triple_134_p2_w1_minus', expression=lambda x: sin(1*x + 0.2) + 0.8*cos(3*x + 0.9) - 0.4*sin(4*x + 0.4), particle_reference=0.0081846244732344253),
    Observable(name='obs_triple_134_p1_w3_minus', expression=lambda x: sin(1*x + 1.1) + 1.0*cos(3*x + 0.2) - 0.5*sin(4*x + -0.5), particle_reference=0.013099542443050449),
    Observable(name='obs_triple_234_p1_w2_minus', expression=lambda x: sin(2*x + 1.1) + 0.6*cos(3*x + 0.2) - 0.8*sin(4*x + -0.5), particle_reference=0.015260398636746442),
    Observable(name='obs_triple_234_p1_w3_minus', expression=lambda x: sin(2*x + 1.1) + 1.0*cos(3*x + 0.2) - 0.5*sin(4*x + -0.5), particle_reference=0.015582358733116752),
    Observable(name='obs_triple_234_p2_w2_minus', expression=lambda x: sin(2*x + 0.2) + 0.6*cos(3*x + 0.9) - 0.8*sin(4*x + 0.4), particle_reference=0.016833234818539489),
    Observable(name='obs_triple_234_p0_w2_plus', expression=lambda x: sin(2*x + 0.3) + 0.6*cos(3*x + -0.4) + 0.8*sin(4*x + 0.8), particle_reference=0.017051988766603743),
    Observable(name='obs_triple_234_p2_w3_minus', expression=lambda x: sin(2*x + 0.2) + 1.0*cos(3*x + 0.9) - 0.5*sin(4*x + 0.4), particle_reference=0.016565381346781205),
    Observable(name='obs_triple_234_p0_w2_minus', expression=lambda x: sin(2*x + 0.3) + 0.6*cos(3*x + -0.4) - 0.8*sin(4*x + 0.8), particle_reference=0.017493912216509422),

    # Broad localised waves: maximum Fourier frequency 4
    Observable(name='obs_local_m1_k1_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * sin(1*x + 0.3), particle_reference=0.00050668914530507814),
    Observable(name='obs_local_m1_k1_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * cos(1*x + 0.3), particle_reference=0.00049081651054572184),
    Observable(name='obs_local_m1_k3_diagonal_c7_p', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**1 * sin(3*x + 1.0853981633974483), particle_reference=0.0033037782227638424),
    Observable(name='obs_local_m1_k1_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**1 * cos(1*x + 0.3), particle_reference=0.00044761623455652488),
    Observable(name='obs_local_m1_k1_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**1 * sin(1*x + 0.3), particle_reference=0.00047348501376151542),
    Observable(name='obs_local_m1_k3_diagonal_c3_m', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * sin(3*x + -0.48539816339744829), particle_reference=0.0033037782228206025),
    Observable(name='obs_local_m1_k1_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**1 * sin(1*x + 0.3), particle_reference=0.00043028473777845244),
    Observable(name='obs_local_m1_k3_diagonal_c3_p', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * sin(3*x + 1.0853981633974483), particle_reference=0.0033037782228248214),
    Observable(name='obs_local_m1_k2_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.001655728906852616),
    Observable(name='obs_local_m1_k2_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0016268576495445386),
    Observable(name='obs_local_m1_k2_sin_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0016347044307953862),
    Observable(name='obs_local_m1_k2_cos_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0017171735864652815),
    Observable(name='obs_local_m1_k2_sin_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0015329026687767033),
    Observable(name='obs_local_m1_k2_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0016481744780918184),
    Observable(name='obs_local_m1_k2_sin_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0015125541380593133),
    Observable(name='obs_local_m1_k2_cos_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0015992315479438635),
    Observable(name='obs_local_m1_k2_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.001622524775331452),
    Observable(name='obs_local_m1_k2_cos_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.001660061781062816),
    Observable(name='obs_local_m1_k2_sin_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0016957988469964436),
    Observable(name='obs_local_m1_k2_cos_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0016560791702638078),
    Observable(name='obs_local_m1_k2_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0016525073522747069),
    Observable(name='obs_local_m1_k2_cos_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0015285697945961463),
    Observable(name='obs_local_m1_k2_sin_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**1 * sin(2*x + 0.3), particle_reference=0.0016206062873845017),
    Observable(name='obs_local_m1_k2_cos_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**1 * cos(2*x + 0.3), particle_reference=0.0014911793986224497),
    Observable(name='obs_local_m1_k3_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0035303789633160942),
    Observable(name='obs_local_m1_k3_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0035303789633095717),
    Observable(name='obs_local_m1_k3_sin_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0036223076303322777),
    Observable(name='obs_local_m1_k3_cos_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0036223076303359414),
    Observable(name='obs_local_m1_k3_sin_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0033957068898384235),
    Observable(name='obs_local_m1_k3_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0033957068898538278),
    Observable(name='obs_local_m1_k3_sin_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0033037782228175216),
    Observable(name='obs_local_m1_k3_cos_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0033037782228278467),
    Observable(name='obs_local_m1_k3_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0035303789633069627),
    Observable(name='obs_local_m1_k3_cos_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0035303789633122362),
    Observable(name='obs_local_m1_k3_sin_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.003622307630326338),
    Observable(name='obs_local_m1_k3_cos_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0036223076303409651),
    Observable(name='obs_local_m1_k3_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0033957068898392562),
    Observable(name='obs_local_m1_k3_cos_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0033957068898583243),
    Observable(name='obs_local_m1_k3_sin_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**1 * sin(3*x + 0.3), particle_reference=0.0033037782228245716),
    Observable(name='obs_local_m1_k3_cos_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**1 * cos(3*x + 0.3), particle_reference=0.0033037782228291512),
    Observable(name='obs_local_m2_k1_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**2 * sin(1*x + 0.3), particle_reference=0.00039893997991159724),
    Observable(name='obs_local_m2_k1_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**2 * cos(1*x + 0.3), particle_reference=0.00045831839216223247),
    Observable(name='obs_local_m2_k1_sin_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**2 * sin(1*x + 0.3), particle_reference=0.0005069063193073875),
    Observable(name='obs_local_m2_k1_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**2 * cos(1*x + 0.3), particle_reference=0.00034688853708643441),
    Observable(name='obs_local_m2_k1_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**2 * sin(1*x + 0.3), particle_reference=0.00038590418583855923),
    Observable(name='obs_local_m2_k1_cos_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**2 * cos(1*x + 0.3), particle_reference=0.00049508879539808537),
    Observable(name='obs_local_m2_k1_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**2 * sin(1*x + 0.3), particle_reference=0.00040720711391670217),
    Observable(name='obs_local_m2_k1_cos_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**2 * cos(1*x + 0.3), particle_reference=0.00042659635696429277),
    Observable(name='obs_local_m2_k2_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0013143816662503915),
    Observable(name='obs_local_m2_k2_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0012938114418159508),
    Observable(name='obs_local_m2_k2_sin_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0013265059060189044),
    Observable(name='obs_local_m2_k2_cos_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.001393701457630292),
    Observable(name='obs_local_m2_k2_sin_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0011384222469353611),
    Observable(name='obs_local_m2_k2_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0012237928853707225),
    Observable(name='obs_local_m2_k2_sin_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0011074593426297907),
    Observable(name='obs_local_m2_k2_cos_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0011671237151780756),
    Observable(name='obs_local_m2_k2_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0012658858925437833),
    Observable(name='obs_local_m2_k2_cos_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0012951218653923513),
    Observable(name='obs_local_m2_k2_sin_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0013749577486547038),
    Observable(name='obs_local_m2_k2_cos_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0013505116759620628),
    Observable(name='obs_local_m2_k2_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0012479975956303652),
    Observable(name='obs_local_m2_k2_cos_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0011539612088184714),
    Observable(name='obs_local_m2_k2_sin_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**2 * sin(2*x + 0.3), particle_reference=0.0011577644040532686),
    Observable(name='obs_local_m2_k2_cos_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**2 * cos(2*x + 0.3), particle_reference=0.0010553505526303408),
    Observable(name='obs_local_m3_k1_sin_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00035127815075390589),
    Observable(name='obs_local_m3_k1_cos_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00047621746733131354),
    Observable(name='obs_local_m3_k1_sin_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00051381898134308934),
    Observable(name='obs_local_m3_k1_cos_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00036053639559850692),
    Observable(name='obs_local_m3_k1_sin_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00050799941052828701),
    Observable(name='obs_local_m3_k1_cos_c2', expression=lambda x: ((1 + cos(x - (2*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00029605054962032751),
    Observable(name='obs_local_m3_k1_sin_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00033726419830169829),
    Observable(name='obs_local_m3_k1_cos_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00040646594132709435),
    Observable(name='obs_local_m3_k1_sin_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00034417303220919682),
    Observable(name='obs_local_m3_k1_cos_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00050937102346007568),
    Observable(name='obs_local_m3_k1_sin_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00045269817978224602),
    Observable(name='obs_local_m3_k1_cos_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00041875230260293717),
    Observable(name='obs_local_m3_k1_sin_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00042958964407815992),
    Observable(name='obs_local_m3_k1_cos_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.00035252001976499719),
    Observable(name='obs_local_m3_k1_sin_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**3 * sin(1*x + 0.3), particle_reference=0.00031893585447839712),
    Observable(name='obs_local_m3_k1_cos_c7', expression=lambda x: ((1 + cos(x - (7*pi/4)))/2)**3 * cos(1*x + 0.3), particle_reference=0.0004587274443064171),

    # Raised-cosine bumps: powers 2, 3 and 4
    Observable(name='obs_bump_m2_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**2, particle_reference=0.00027128020201633296),
    Observable(name='obs_bump_m3_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**3, particle_reference=0.00032592331581132727),
    Observable(name='obs_bump_m3_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**3, particle_reference=0.00034914982972164554),
    Observable(name='obs_bump_m4_c0', expression=lambda x: ((1 + cos(x - (0*pi/4)))/2)**4, particle_reference=0.00038383618824541776),
    Observable(name='obs_bump_m4_c1', expression=lambda x: ((1 + cos(x - (1*pi/4)))/2)**4, particle_reference=0.00042128116360123924),
    Observable(name='obs_bump_m4_c3', expression=lambda x: ((1 + cos(x - (3*pi/4)))/2)**4, particle_reference=0.00037382190946147476),
    Observable(name='obs_bump_m4_c4', expression=lambda x: ((1 + cos(x - (4*pi/4)))/2)**4, particle_reference=0.00045136253113758906),
    Observable(name='obs_bump_m4_c5', expression=lambda x: ((1 + cos(x - (5*pi/4)))/2)**4, particle_reference=0.00041375069636148676),
    Observable(name='obs_bump_m4_c6', expression=lambda x: ((1 + cos(x - (6*pi/4)))/2)**4, particle_reference=0.00038928325411086151),

    # Low-degree Fejer localisation kernels
    Observable(name='obs_fejer_3_c0', expression=lambda x: (1 + 1.5*cos(1*(x - (0*pi/4))) + 1*cos(2*(x - (0*pi/4))) + 0.5*cos(3*(x - (0*pi/4))))/4, particle_reference=0.00050273052862401246),
    Observable(name='obs_fejer_3_c1', expression=lambda x: (1 + 1.5*cos(1*(x - (1*pi/4))) + 1*cos(2*(x - (1*pi/4))) + 0.5*cos(3*(x - (1*pi/4))))/4, particle_reference=0.00055524282423907723),
    Observable(name='obs_fejer_3_c2', expression=lambda x: (1 + 1.5*cos(1*(x - (2*pi/4))) + 1*cos(2*(x - (2*pi/4))) + 0.5*cos(3*(x - (2*pi/4))))/4, particle_reference=0.000549362765394662),
    Observable(name='obs_fejer_3_c3', expression=lambda x: (1 + 1.5*cos(1*(x - (3*pi/4))) + 1*cos(2*(x - (3*pi/4))) + 0.5*cos(3*(x - (3*pi/4))))/4, particle_reference=0.00046005717246669353),
    Observable(name='obs_fejer_3_c4', expression=lambda x: (1 + 1.5*cos(1*(x - (4*pi/4))) + 1*cos(2*(x - (4*pi/4))) + 0.5*cos(3*(x - (4*pi/4))))/4, particle_reference=0.00057393435611222121),
    Observable(name='obs_fejer_3_c5', expression=lambda x: (1 + 1.5*cos(1*(x - (5*pi/4))) + 1*cos(2*(x - (5*pi/4))) + 0.5*cos(3*(x - (5*pi/4))))/4, particle_reference=0.00054730224775581537),
    Observable(name='obs_fejer_3_c6', expression=lambda x: (1 + 1.5*cos(1*(x - (6*pi/4))) + 1*cos(2*(x - (6*pi/4))) + 0.5*cos(3*(x - (6*pi/4))))/4, particle_reference=0.0004893886088619126),
    Observable(name='obs_fejer_3_c7', expression=lambda x: (1 + 1.5*cos(1*(x - (7*pi/4))) + 1*cos(2*(x - (7*pi/4))) + 0.5*cos(3*(x - (7*pi/4))))/4, particle_reference=0.00055281401451173773),
    Observable(name='obs_fejer_4_c0', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (0*pi/4))) + 1.2*cos(2*(x - (0*pi/4))) + 0.80000000000000004*cos(3*(x - (0*pi/4))) + 0.39999999999999991*cos(4*(x - (0*pi/4))))/5, particle_reference=0.00068557555921849866),
    Observable(name='obs_fejer_4_c1', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (1*pi/4))) + 1.2*cos(2*(x - (1*pi/4))) + 0.80000000000000004*cos(3*(x - (1*pi/4))) + 0.39999999999999991*cos(4*(x - (1*pi/4))))/5, particle_reference=0.00074363441676039699),
    Observable(name='obs_fejer_4_c2', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (2*pi/4))) + 1.2*cos(2*(x - (2*pi/4))) + 0.80000000000000004*cos(3*(x - (2*pi/4))) + 0.39999999999999991*cos(4*(x - (2*pi/4))))/5, particle_reference=0.00063466536703238319),
    Observable(name='obs_fejer_4_c3', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (3*pi/4))) + 1.2*cos(2*(x - (3*pi/4))) + 0.80000000000000004*cos(3*(x - (3*pi/4))) + 0.39999999999999991*cos(4*(x - (3*pi/4))))/5, particle_reference=0.00056643932308483858),
    Observable(name='obs_fejer_4_c4', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (4*pi/4))) + 1.2*cos(2*(x - (4*pi/4))) + 0.80000000000000004*cos(3*(x - (4*pi/4))) + 0.39999999999999991*cos(4*(x - (4*pi/4))))/5, particle_reference=0.00070525149587366553),
    Observable(name='obs_fejer_4_c5', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (5*pi/4))) + 1.2*cos(2*(x - (5*pi/4))) + 0.80000000000000004*cos(3*(x - (5*pi/4))) + 0.39999999999999991*cos(4*(x - (5*pi/4))))/5, particle_reference=0.00074144017684946162),
    Observable(name='obs_fejer_4_c6', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (6*pi/4))) + 1.2*cos(2*(x - (6*pi/4))) + 0.80000000000000004*cos(3*(x - (6*pi/4))) + 0.39999999999999991*cos(4*(x - (6*pi/4))))/5, particle_reference=0.00061809255422545784),
    Observable(name='obs_fejer_4_c7', expression=lambda x: (1 + 1.6000000000000001*cos(1*(x - (7*pi/4))) + 1.2*cos(2*(x - (7*pi/4))) + 0.80000000000000004*cos(3*(x - (7*pi/4))) + 0.39999999999999991*cos(4*(x - (7*pi/4))))/5, particle_reference=0.00059207105963578199),

    # Squared degree-2 Fejer bumps: maximum frequency 4
    Observable(name='obs_fejer2_squared_c0', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (0*pi/4))) + 0.66666666666666674*cos(2*(x - (0*pi/4))))/3)**2, particle_reference=0.00047754440998579173),
    Observable(name='obs_fejer2_squared_c1', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (1*pi/4))) + 0.66666666666666674*cos(2*(x - (1*pi/4))))/3)**2, particle_reference=0.00052665252548336761),
    Observable(name='obs_fejer2_squared_c2', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (2*pi/4))) + 0.66666666666666674*cos(2*(x - (2*pi/4))))/3)**2, particle_reference=0.00050860780746120327),
    Observable(name='obs_fejer2_squared_c3', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (3*pi/4))) + 0.66666666666666674*cos(2*(x - (3*pi/4))))/3)**2, particle_reference=0.00042882740581073886),
    Observable(name='obs_fejer2_squared_c4', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (4*pi/4))) + 0.66666666666666674*cos(2*(x - (4*pi/4))))/3)**2, particle_reference=0.00053690261736227818),
    Observable(name='obs_fejer2_squared_c5', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (5*pi/4))) + 0.66666666666666674*cos(2*(x - (5*pi/4))))/3)**2, particle_reference=0.00052003296018454659),
    Observable(name='obs_fejer2_squared_c6', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (6*pi/4))) + 0.66666666666666674*cos(2*(x - (6*pi/4))))/3)**2, particle_reference=0.00045861107910843968),
    Observable(name='obs_fejer2_squared_c7', expression=lambda x: ((1 + 1.3333333333333335*cos(1*(x - (7*pi/4))) + 0.66666666666666674*cos(2*(x - (7*pi/4))))/3)**2, particle_reference=0.00050615302242150439),

    # Squared low-degree cosine bumps: maximum frequency 4
    Observable(name='obs_bump_squared_profile2_c3', expression=lambda x: ((1 + 0.8*cos(x - (3*pi/4)) + 0.8*cos(2*(x - (3*pi/4))))/2.6000000000000001)**2, particle_reference=0.00046843841707636114),
    Observable(name='obs_bump_squared_profile1_c3', expression=lambda x: ((1 + 1.0*cos(x - (3*pi/4)) + 0.8*cos(2*(x - (3*pi/4))))/2.7999999999999998)**2, particle_reference=0.00045702550511256268),
    Observable(name='obs_bump_squared_profile2_c0', expression=lambda x: ((1 + 0.8*cos(x - (0*pi/4)) + 0.8*cos(2*(x - (0*pi/4))))/2.6000000000000001)**2, particle_reference=0.0005421789726223758),
    Observable(name='obs_bump_squared_profile2_c6', expression=lambda x: ((1 + 0.8*cos(x - (6*pi/4)) + 0.8*cos(2*(x - (6*pi/4))))/2.6000000000000001)**2, particle_reference=0.00050642207463388877),
    Observable(name='obs_bump_squared_profile1_c0', expression=lambda x: ((1 + 1.0*cos(x - (0*pi/4)) + 0.8*cos(2*(x - (0*pi/4))))/2.7999999999999998)**2, particle_reference=0.00052496132091109371),
    Observable(name='obs_bump_squared_profile1_c6', expression=lambda x: ((1 + 1.0*cos(x - (6*pi/4)) + 0.8*cos(2*(x - (6*pi/4))))/2.7999999999999998)**2, particle_reference=0.00049313537361492243),
    Observable(name='obs_bump_squared_profile2_c5', expression=lambda x: ((1 + 0.8*cos(x - (5*pi/4)) + 0.8*cos(2*(x - (5*pi/4))))/2.6000000000000001)**2, particle_reference=0.00059039280268599614),

    # Aligned-indicator controls
    Observable(name='obs_indicator_q1_0', expression=lambda x: conditional(And(x >= (0.0), x <= (pi/2)), 1.0, 0.0), particle_reference=0.0081515731858798901),
    Observable(name='obs_indicator_q1_1', expression=lambda x: conditional(And(x >= (pi/2), x <= (pi)), 1.0, 0.0), particle_reference=0.0066273617539507335),
    Observable(name='obs_indicator_q1_2', expression=lambda x: conditional(And(x >= (pi), x <= (3*pi/2)), 1.0, 0.0), particle_reference=0.0079111873323146065),
    Observable(name='obs_indicator_q1_3', expression=lambda x: conditional(And(x >= (3*pi/2), x <= (2*pi)), 1.0, 0.0), particle_reference=0.0094353987642436521),
    Observable(name='obs_indicator_half_0', expression=lambda x: conditional(And(x >= (0.0), x <= (pi)), 1.0, 0.0), particle_reference=0.0091223860752028818),
    Observable(name='obs_indicator_half_1', expression=lambda x: conditional(And(x >= (pi/2), x <= (3*pi/2)), 1.0, 0.0), particle_reference=0.0069403744429915593),

    # Broad misaligned indicators
    Observable(name='obs_indicator_cut_v2_01', expression=lambda x: conditional(And(x >= 0.09861, x <= 2.96953), 1.0, 0.0), particle_reference=0.0094675106703314693),
    Observable(name='obs_indicator_cut_v2_02', expression=lambda x: conditional(And(x >= 2.97267, x <= 6.17165), 1.0, 0.0), particle_reference=0.0085192149299713749),
    Observable(name='obs_indicator_cut_v2_03', expression=lambda x: conditional(And(x >= 0.12768, x <= 3.23562), 1.0, 0.0), particle_reference=0.0096983138429054261),
    Observable(name='obs_indicator_cut_v2_04', expression=lambda x: conditional(And(x >= 3.23585, x <= 6.11345), 1.0, 0.0), particle_reference=0.0083352995378189743),
    Observable(name='obs_indicator_cut_v2_05', expression=lambda x: conditional(And(x >= 4.80681, x <= 6.12541), 1.0, 0.0), particle_reference=0.0081605602123327459),
    Observable(name='obs_indicator_cut_v2_06', expression=lambda x: conditional(And(x >= 2.03922, x <= 6.15771), 1.0, 0.0), particle_reference=0.0079954450995417536),
    Observable(name='obs_indicator_cut_v2_07', expression=lambda x: conditional(And(x >= 4.62051, x <= 6.10066), 1.0, 0.0), particle_reference=0.0089213500808069668),
    Observable(name='obs_indicator_cut_v2_08', expression=lambda x: conditional(And(x >= 0.13412, x <= 4.13309), 1.0, 0.0), particle_reference=0.011460295079462779),
    Observable(name='obs_indicator_cut_v2_09', expression=lambda x: conditional(And(x >= 4.22875, x <= 6.17442), 1.0, 0.0), particle_reference=0.010387823030630572),
    Observable(name='obs_indicator_cut_v2_10', expression=lambda x: conditional(And(x >= 0.10743, x <= 2.15384), 1.0, 0.0), particle_reference=0.0092287074704067162),
    Observable(name='obs_indicator_cut_v2_11', expression=lambda x: conditional(And(x >= 2.26544, x <= 6.15929), 1.0, 0.0), particle_reference=0.0083322719328131623),
    Observable(name='obs_indicator_cut_v2_12', expression=lambda x: conditional(And(x >= 4.05969, x <= 6.16641), 1.0, 0.0), particle_reference=0.010324172816508603),
    Observable(name='obs_indicator_cut_v2_13', expression=lambda x: conditional(And(x >= 2.59448, x <= 6.14635), 1.0, 0.0), particle_reference=0.008448297408810479),
    Observable(name='obs_indicator_cut_v2_14', expression=lambda x: conditional(And(x >= 2.95152, x <= 4.58460), 1.0, 0.0), particle_reference=0.0084429504151145585),
    Observable(name='obs_indicator_cut_v2_15', expression=lambda x: conditional(And(x >= 2.99609, x <= 4.13261), 1.0, 0.0), particle_reference=0.0093727325372741643),
    Observable(name='obs_indicator_cut_v2_16', expression=lambda x: conditional(And(x >= 1.44478, x <= 4.62797), 1.0, 0.0), particle_reference=0.0074384263086384461),
    Observable(name='obs_indicator_cut_v2_17', expression=lambda x: conditional(And(x >= 3.00267, x <= 5.30754), 1.0, 0.0), particle_reference=0.0054831525996613117),
    Observable(name='obs_indicator_cut_v2_18', expression=lambda x: conditional(And(x >= 0.09967, x <= 2.45761), 1.0, 0.0), particle_reference=0.0095067935644280177),
    Observable(name='obs_indicator_cut_v2_19', expression=lambda x: conditional(And(x >= 2.15423, x <= 3.25588), 1.0, 0.0), particle_reference=0.0073851646995836129),
    Observable(name='obs_indicator_cut_v2_20', expression=lambda x: conditional(And(x >= 0.12585, x <= 2.73685), 1.0, 0.0), particle_reference=0.0096038963507646402),
)


class RunningStatistics:
    """Per-observable Welford moments, mergeable across independent workers."""

    def __init__(self, size):
        self.count = 0
        self.mean = np.zeros(size)
        self.m2 = np.zeros(size)
        self.minimum = np.full(size, np.inf)
        self.maximum = np.full(size, -np.inf)

    def update(self, values):
        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite Monte Carlo sample")
        self.count += 1
        delta = values - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (values - self.mean)
        self.minimum = np.minimum(self.minimum, values)
        self.maximum = np.maximum(self.maximum, values)

    def merge(self, other):
        if not other.count:
            return
        count = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta**2 * (self.count * other.count / count)
        self.mean += delta * (other.count / count)
        self.minimum = np.minimum(self.minimum, other.minimum)
        self.maximum = np.maximum(self.maximum, other.maximum)
        self.count = count


def projected_dg_initial(mesh, V, expression):
    """L2 projection: (rho0_h, v_h) = (rho0, v_h)."""
    mass = float(assemble(expression * dx(degree=16)))
    if not np.isclose(mass, 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"Initial density has mass {mass}, not 1")
    rho0_h = Function(V, name="rho0_projected")
    rho0_h.project(expression, quadrature_degree=16)
    return rho0_h


def indicator_interval(expression, coordinate):
    """Read [a,b] from conditional(And(x >= a, x <= b), 1, 0)."""
    if type(expression).__name__ != "Conditional":
        return None

    condition, yes, no = expression.ufl_operands
    if (type(condition).__name__ != "AndCondition"
            or float(yes) != 1.0 or float(no) != 0.0):
        raise ValueError("Only simple interval-indicator conditionals are supported")

    bounds = {}
    for inequality in condition.ufl_operands:
        side, value = inequality.ufl_operands
        if str(side) != str(coordinate):
            raise ValueError("Indicator bounds must compare x with a constant")
        kind = type(inequality).__name__
        if kind in ("GE", "GT"):
            bounds["left"] = float(value)
        elif kind in ("LE", "LT"):
            bounds["right"] = float(value)
        else:
            raise ValueError(f"Unsupported indicator inequality: {kind}")

    if set(bounds) != {"left", "right"}:
        raise ValueError("Indicator must have one lower and one upper bound")
    return bounds["left"], bounds["right"]


def cut_indicator_dual_vector(V, left, right):
    """Exactly integrate (1_[left,right], e_i) over each 1D DG cell."""
    if not (0 <= left < right <= LENGTH):
        raise ValueError("Indicator bounds must satisfy 0 <= left < right <= LENGTH")

    mesh = V.mesh()
    dofs = V.cell_node_list
    coordinate_field = mesh.coordinates
    coordinate_dofs = coordinate_field.function_space().cell_node_list
    coordinates = coordinate_field.dat.data_ro_with_halos.reshape(-1)
    cell_endpoints = coordinates[coordinate_dofs]
    if cell_endpoints.shape != (len(dofs), 2):
        raise ValueError("Expected an affine 1D mesh with two coordinate nodes per cell")

    degree = V.ufl_element().degree()
    nodes, weights = np.polynomial.legendre.leggauss((degree + 2) // 2)
    fiat = V.finat_element.fiat_equivalent
    result = np.zeros(V.dim())
    h = LENGTH / len(dofs)

    for cell, (x0, x1) in enumerate(cell_endpoints):
        # Unwrap the periodic seam, preserving the reference-cell orientation.
        if x1 - x0 > LENGTH / 2:
            x1 -= LENGTH
        elif x0 - x1 > LENGTH / 2:
            x1 += LENGTH
        jacobian = x1 - x0
        if not np.isclose(abs(jacobian), h, rtol=1e-10, atol=1e-12):
            raise ValueError("Unexpected periodic cell geometry")
        cell_left, cell_right = sorted((x0, x1))

        for shift in (-LENGTH, 0.0, LENGTH):
            a = max(cell_left, left + shift)
            b = min(cell_right, right + shift)
            if b <= a:
                continue
            physical_points = (a+b)/2 + (b-a)/2 * nodes
            reference_points = [((t-x0)/jacobian,) for t in physical_points]
            basis = fiat.tabulate(0, reference_points)[(0,)]
            np.add.at(result, dofs[cell], basis @ (weights * (b-a)/2))

    # Partition of unity: integral of the indicator must equal its length.
    if not np.isclose(result.sum(), right-left, rtol=1e-10, atol=1e-10):
        raise ValueError("Cut-element indicator integration failed its mass check")
    return result


def observable_dual_vector(V, expression):
    """w_i = (phi, e_i) = (Pi_h phi, e_i): no projection solve needed."""
    interval = indicator_interval(expression, SpatialCoordinate(V.mesh())[0])
    if interval is not None:
        left, right = interval
        h = LENGTH / len(V.cell_node_list)
        aligned = all(np.isclose(t / h, round(t / h), rtol=0, atol=1e-10)
                      for t in interval)
        if not aligned:
            return cut_indicator_dual_vector(V, left, right)

    v = TestFunction(V)
    return assemble(
        expression * v * dx(degree=OBSERVABLE_QUADRATURE_DEGREE)
    ).dat.data_ro.copy()


def available_workers():
    """Use the SLURM allocation, not the whole shared node."""
    n = mp.cpu_count()
    if hasattr(os, "sched_getaffinity"):
        n = min(n, len(os.sched_getaffinity(0)))
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        n = min(n, int(os.environ["SLURM_CPUS_PER_TASK"]))
    return max(1, min(n, REALISATIONS))


# -------------------- Standalone DG solver and noise -------------------------

class CellLocalDGNoise:
    """Cell-local PyOP2 noise for DG(p) with a vector DG(p-1) gradient.
    
    The density is in DG(p), the sampled vector field in DG(p-1)^d.

    ``sample(rho_h)`` accepts the *unclipped* DG density and evaluates
    rho_h^+ = max(rho_h, 0) at the quadrature points.

    ``field`` is the coefficient field Z = H^{-1} R(rho_h^+) xi,
    where R R^T is the density-weighted vector mass matrix.

    The stochastic load is sqrt(2*kappa*dt/N) * B.T @ Z.
    """

    def __init__(
        self,
        mesh,
        density_space,
        degree: int,
        dt: float,
        kappa: float,
        num_particles: int,
        variant: str = "equispaced",
        *,
        seed: int | None = None,
        quadrature_degree: int | None = None,
    ):
        if degree < 1:
            raise ValueError("degree must be >= 1")
        if dt <= 0 or kappa <= 0 or num_particles <= 0:
            raise ValueError("dt, kappa and num_particles must be positive")
        self.mesh = mesh
        self.density_space = density_space
        self.degree = degree
        self.variant = variant
        self.coefficient = np.sqrt(2.0 * kappa * dt / num_particles)
        self.quadrature_degree = (
            max(4 * degree + 8, 12)
            if quadrature_degree is None
            else quadrature_degree
        )
        if self.quadrature_degree < 1:
            raise ValueError("quadrature_degree must be positive")
        self.rng = self._make_rng(mesh.comm, seed)
        self.space = VectorFunctionSpace(
            mesh, "DG", degree - 1, variant=variant
        )
        self.field = Function(self.space, name="dk_noise")
        self._setup_cell_factor_sampler()

    @staticmethod
    def _make_rng(comm, seed):
        if comm.size == 1:
            return np.random.default_rng(seed)
        if seed is None:
            entropy = np.random.SeedSequence().entropy if comm.rank == 0 else None
            seed = comm.bcast(entropy, root=0)
        streams = np.random.SeedSequence(seed).spawn(comm.size)
        return np.random.default_rng(streams[comm.rank])

    def _setup_cell_factor_sampler(self):
        """
        Set up the elementwise DG(p-1) weighted-mass factorisation.
        """
        self._rho_weight = Function(self.density_space)
        self._unit_noise = Function(self.space)
        if np.issubdtype(np.dtype(PETSc.ScalarType), np.complexfloating):
            raise NotImplementedError(
                "The cell-local Dean-Kawasaki noise sampler requires "
                "a real-valued PETSc build"
            )
        scalar_noise_space = FunctionSpace(
            self.mesh, "DG", self.degree - 1, variant=self.variant
        )
        quadrature_element = FiniteElement(
            "Quadrature",
            self.mesh.ufl_cell(),
            degree=self.quadrature_degree,
            quad_scheme="default",
        )
        quadrature_space = FunctionSpace(self.mesh, quadrature_element)
        self._physical_quadrature_weights = Function(
            quadrature_space, name="physical_quadrature_weights"
        )
        self._physical_quadrature_weights.interpolate(
            QuadratureWeight(self.mesh) * abs(JacobianDeterminant(self.mesh))
        )
        quadrature_fiat = quadrature_space.finat_element.fiat_equivalent
        quadrature_points = np.asarray(quadrature_fiat._points)
        zero_derivative = (0,) * self.mesh.topological_dimension()
        noise_basis = np.asarray(
            scalar_noise_space.finat_element.fiat_equivalent.tabulate(
                0, quadrature_points
            )[zero_derivative],
            dtype=PETSc.ScalarType,
        )
        density_basis = np.asarray(
            self.density_space.finat_element.fiat_equivalent.tabulate(
                0, quadrature_points
            )[zero_derivative],
            dtype=PETSc.ScalarType,
        )
        self._num_local_noise_dofs, num_quadrature_points = noise_basis.shape
        num_local_density_dofs, density_num_quadrature_points = density_basis.shape
        if density_num_quadrature_points != num_quadrature_points:
            raise RuntimeError("Density and noise basis quadrature tables do not match")
        geometric_dimension = self.mesh.geometric_dimension()
        self._noise_basis = op2.Global(
            noise_basis.size,
            np.ascontiguousarray(noise_basis).reshape(-1),
            PETSc.ScalarType,
            "dk_noise_basis",
            comm=self.mesh.comm,
        )
        self._density_basis = op2.Global(
            density_basis.size,
            np.ascontiguousarray(density_basis).reshape(-1),
            PETSc.ScalarType,
            "dk_density_basis",
            comm=self.mesh.comm,
        )
        mass_factor_space = TensorFunctionSpace(
            self.mesh,
            "DG",
            0,
            shape=(self._num_local_noise_dofs, self._num_local_noise_dofs),
        )
        self._mass_factor = Function(mass_factor_space, name="dk_local_mass_cholesky")
        mass_kernel = op2.Kernel(
            self._mass_factor_kernel_code(
                self._num_local_noise_dofs, num_quadrature_points
            ),
            "dk_mass_factor",
            requires_zeroed_output_arguments=False,
        )
        mass_loop = op2.ParLoop(
            mass_kernel,
            self.mesh.cell_set,
            self._mass_factor.dat(op2.WRITE, self._mass_factor.cell_node_map()),
            self._physical_quadrature_weights.dat(
                op2.READ, self._physical_quadrature_weights.cell_node_map()
            ),
            self._noise_basis(op2.READ),
        )
        with PETSc.Log.Event("dk p-1 setup local mass factors"):
            mass_loop()
        factor_kernel = op2.Kernel(
            self._factor_kernel_code(
                self._num_local_noise_dofs,
                num_local_density_dofs,
                num_quadrature_points,
                geometric_dimension,
            ),
            "dk_noise_factor",
            requires_zeroed_output_arguments=False,
        )
        self._factor_loop = op2.ParLoop(
            factor_kernel,
            self.mesh.cell_set,
            self.field.dat(op2.WRITE, self.field.cell_node_map()),
            self._rho_weight.dat(op2.READ, self._rho_weight.cell_node_map()),
            self._physical_quadrature_weights.dat(
                op2.READ, self._physical_quadrature_weights.cell_node_map()
            ),
            self._unit_noise.dat(op2.READ, self._unit_noise.cell_node_map()),
            self._mass_factor.dat(op2.READ, self._mass_factor.cell_node_map()),
            self._noise_basis(op2.READ),
            self._density_basis(op2.READ),
        )

    @staticmethod
    def _mass_factor_kernel_code(num_noise_dofs, num_quadrature_points):
        return f"""
#include <math.h>
void dk_mass_factor(
    PetscScalar *restrict factor,
    const PetscScalar *restrict weights,
    const PetscScalar *restrict basis)
{{
    const int n = {num_noise_dofs};
    const int nq = {num_quadrature_points};
    PetscScalar mass[{num_noise_dofs * num_noise_dofs}];
    for (int i = 0; i < n * n; ++i) {{
        mass[i] = 0.0;
        factor[i] = 0.0;
    }}
    for (int q = 0; q < nq; ++q)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                mass[i*n + j] += weights[q]
                    * basis[i*nq + q] * basis[j*nq + q];
    /* Unpivoted Cholesky is safe here: this is the unweighted DG mass. */
    for (int k = 0; k < n; ++k) {{
        PetscScalar diagonal = mass[k*n + k];
        for (int j = 0; j < k; ++j)
            diagonal -= factor[k*n + j] * factor[k*n + j];
        factor[k*n + k] = sqrt(diagonal);
        for (int i = k + 1; i < n; ++i) {{
            PetscScalar entry = mass[i*n + k];
            for (int j = 0; j < k; ++j)
                entry -= factor[i*n + j] * factor[k*n + j];
            factor[i*n + k] = entry / factor[k*n + k];
        }}
    }}
}}
"""

    @staticmethod
    def _factor_kernel_code(
        num_noise_dofs,
        num_density_dofs,
        num_quadrature_points,
        geometric_dimension,
    ):
        real_epsilon = np.finfo(PETSc.RealType).eps
        return f"""
#include <math.h>
void dk_noise_factor(
    PetscScalar *restrict output,
    const PetscScalar *restrict density,
    const PetscScalar *restrict weights,
    const PetscScalar *restrict normal,
    const PetscScalar *restrict mass_factor,
    const PetscScalar *restrict noise_basis,
    const PetscScalar *restrict density_basis)
{{
    const int n = {num_noise_dofs};
    const int nrho = {num_density_dofs};
    const int nq = {num_quadrature_points};
    const int dimension = {geometric_dimension};
    PetscScalar matrix[{num_noise_dofs * num_noise_dofs}];
    PetscScalar factor[{num_noise_dofs * num_noise_dofs}];
    PetscScalar permuted[{num_noise_dofs * geometric_dimension}];
    PetscScalar rhs[{num_noise_dofs * geometric_dimension}];
    PetscScalar work[{num_noise_dofs}];
    int permutation[{num_noise_dofs}];
    for (int i = 0; i < n*n; ++i) {{
        matrix[i] = 0.0;
        factor[i] = 0.0;
    }}
    for (int i = 0; i < n; ++i)
        permutation[i] = i;
    /*
     * Assemble the scalar cell block
     * P_K = integral_K max(rho, 0) phi_i phi_j.
     * The same block applies independently to every vector component.
     */
    for (int q = 0; q < nq; ++q) {{
        PetscScalar positive_density = 0.0;
        for (int a = 0; a < nrho; ++a)
            positive_density += density[a] * density_basis[a*nq + q];
        positive_density = fmax(positive_density, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                matrix[i*n + j] += weights[q] * positive_density
                    * noise_basis[i*nq + q] * noise_basis[j*nq + q];
    }}
    /*
     * Diagonally pivoted Cholesky for a positive-semidefinite matrix.
     * On exit P_K[permutation, permutation] = factor factor^T up to
     * roundoff-sized eigenvalues.
     */
    PetscScalar maximum_diagonal = 0.0;
    for (int i = 0; i < n; ++i)
        maximum_diagonal = fmax(
            maximum_diagonal, matrix[i*n + i]
        );
    const PetscScalar tolerance =
        {64.0 * real_epsilon:.17e} * n * maximum_diagonal;
    for (int k = 0; k < n; ++k) {{
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (matrix[i*n + i] > matrix[pivot*n + pivot])
                pivot = i;
        if (matrix[pivot*n + pivot] <= tolerance)
            break;
        if (pivot != k) {{
            for (int j = 0; j < n; ++j) {{
                PetscScalar temporary = matrix[k*n + j];
                matrix[k*n + j] = matrix[pivot*n + j];
                matrix[pivot*n + j] = temporary;
            }}
            for (int i = 0; i < n; ++i) {{
                PetscScalar temporary = matrix[i*n + k];
                matrix[i*n + k] = matrix[i*n + pivot];
                matrix[i*n + pivot] = temporary;
            }}
            for (int j = 0; j < k; ++j) {{
                PetscScalar temporary = factor[k*n + j];
                factor[k*n + j] = factor[pivot*n + j];
                factor[pivot*n + j] = temporary;
            }}
            int temporary = permutation[k];
            permutation[k] = permutation[pivot];
            permutation[pivot] = temporary;
        }}
        factor[k*n + k] = sqrt(fmax(matrix[k*n + k], 0.0));
        for (int i = k + 1; i < n; ++i)
            factor[i*n + k] =
                matrix[i*n + k] / factor[k*n + k];
        for (int i = k + 1; i < n; ++i)
            for (int j = k + 1; j < n; ++j)
                matrix[i*n + j] -=
                    factor[i*n + k] * factor[j*n + k];
    }}
    for (int i = 0; i < n*dimension; ++i) {{
        permuted[i] = 0.0;
        rhs[i] = 0.0;
    }}
    for (int component = 0; component < dimension; ++component) {{
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j)
                permuted[i*dimension + component] +=
                    factor[i*n + j] * normal[j*dimension + component];
        for (int i = 0; i < n; ++i)
            rhs[permutation[i]*dimension + component] =
                permuted[i*dimension + component];
        /* Solve M_K output = rhs using the cached M_K Cholesky factor. */
        for (int i = 0; i < n; ++i) {{
            PetscScalar value = rhs[i*dimension + component];
            for (int j = 0; j < i; ++j)
                value -= mass_factor[i*n + j] * work[j];
            work[i] = value / mass_factor[i*n + i];
        }}
        for (int i = n - 1; i >= 0; --i) {{
            PetscScalar value = work[i];
            for (int j = i + 1; j < n; ++j)
                value -= mass_factor[j*n + i]
                    * output[j*dimension + component];
            output[i*dimension + component] =
                value / mass_factor[i*n + i];
        }}
    }}
}}
"""

    def sample(self, rho_h):
        """Draw one noise realisation from the original DG density rho_h."""
        with PETSc.Log.Event("dk p-1 assign density"):
            self._rho_weight.assign(rho_h)
        with PETSc.Log.Event("dk p-1 draw Gaussian coefficients"):
            self._unit_noise.dat.data[:] = self.rng.standard_normal(
                self._unit_noise.dat.data.shape
            )
        with PETSc.Log.Event("dk p-1 factorise weighted mass"):
            self._factor_loop()
        return self.field



# ----------------------- Shared SIPDG heat / DK solver --------------------
class SIPDGSolver:
    """Single assembly/factorisation shared by heat and DK trajectories.

    A=M+kappa*dt*K_SIP, where K_SIP is the symmetric interior-penalty
    stiffness matrix.  The stochastic load instead uses B.T H^{-1}R xi,
    with B the full DG(p-1) gradient form and H its vector mass matrix.
    """

    def __init__(self, mesh, degree, dt, kappa, num_particles,
                 variant='equispaced', quadrature_degree=None, seed=0):
        if degree not in (1, 2):
            raise ValueError('Supported polynomial degrees: p=1,2')
        self.mesh, self.degree, self.dt = mesh, degree, dt
        self.kappa = kappa
        self.V = FunctionSpace(mesh, 'DG', degree, variant=variant)
        self.W = VectorFunctionSpace(mesh, 'DG', degree-1, variant=variant)
        u, v = TrialFunction(self.V), TestFunction(self.V)
        tau = TestFunction(self.W)
        normal = FacetNormal(mesh)
        h_cell = CellSize(mesh)
        h_facet = (h_cell('+') + h_cell('-')) / 2.0

        # The full DG(p-1) gradient is used ONLY for the noise load B.T @ Z.
        self._M_fd = assemble(inner(u, v)*dx, mat_type='aij')
        self._B_fd = assemble(
            inner(grad(u), tau)*dx
            - inner(jump(u, normal), avg(tau))*dS,
            mat_type='aij',
        )

        # SIPDG drift: volume gradient, two consistency terms, and penalty.
        self._K_fd = assemble(
            inner(grad(u), grad(v))*dx
            - inner(avg(grad(u)), jump(v, normal))*dS
            - inner(avg(grad(v)), jump(u, normal))*dS
            + (SIP_PENALTY / h_facet)
              * inner(jump(u, normal), jump(v, normal))*dS,
            mat_type='aij',
        )
        self.M = self._M_fd.petscmat
        self.B = self._B_fd.petscmat
        K = self._K_fd.petscmat

        self.A = self.M.copy()
        self.A.axpy(
            dt*kappa, K,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )
        self.A.assemble()

        self.ksp = PETSc.KSP().create(comm=mesh.comm)
        self.ksp.setOperators(self.A)
        self.ksp.setType('preonly')
        self.ksp.getPC().setType('lu')
        self.ksp.setUp()

        self.rho = Function(self.V, name='rho')
        self.rhs = self.M.createVecLeft()
        self.noise_rhs = self.M.createVecLeft()
        self.noise = CellLocalDGNoise(
            mesh, self.V, degree, dt, kappa, num_particles,
            variant=variant, seed=seed, quadrature_degree=quadrature_degree,
        )
        if self.noise.space.dim() != self.W.dim():
            raise RuntimeError('Noise space and discrete-gradient space disagree')

    def check_constant_gradient(self, tol=1e-9):
        """Sanity check: the full DG(p-1) gradient annihilates constants."""
        one = Function(self.V).assign(1.0)
        residual = self.B.createVecLeft()
        with one.dat.vec_ro as coefficients:
            self.B.mult(coefficients, residual)
        value = residual.norm()
        if not np.isfinite(value) or value > tol:
            raise RuntimeError(
                f'Discrete gradient of a constant has norm {value:.3g}; '
                'check the periodic facet terms and matrix assembly.'
            )
        return value

    def heat_final(self, rho0_h, nsteps):
        """Backward Euler solution of matching DG heat equation."""
        self.rho.assign(rho0_h)
        for _ in range(nsteps):
            with self.rho.dat.vec as uvec:
                self.M.mult(uvec, self.rhs)
                self.ksp.solve(self.rhs, uvec)
        return self.rho.dat.data_ro.copy()

    def dk_final(self, rho0_h, nsteps, seed):
        """One independent DK realisation. Reuses existing PETSc factorisation."""
        self.rho.assign(rho0_h)
        self.noise.rng = np.random.default_rng(seed)
        for _ in range(nsteps):
            # Noise uses original unclipped rho_h; positive part at quadrature.
            self.noise.sample(self.rho)
            with self.rho.dat.vec as uvec:
                self.M.mult(uvec, self.rhs)
                with self.noise.field.dat.vec_ro as zvec:
                    self.B.multTranspose(zvec, self.noise_rhs)
                self.rhs.axpy(self.noise.coefficient, self.noise_rhs)
                self.ksp.solve(self.rhs, uvec)
        return self.rho

# ------------------------- Monte Carlo experiment ---------------------------
def run_worker(worker_id, start, stop, nx, nsteps):
    """Return running statistics and diagnostics; no worker output files."""
    if PETSc.COMM_WORLD.getSize() != 1:
        raise RuntimeError("Run with --ntasks=1; use multiprocessing for samples")

    start_time = perf_counter()
    mesh = PeriodicIntervalMesh(nx, LENGTH)
    x, = SpatialCoordinate(mesh)
    system = SIPDGSolver(
        mesh, DEGREE, DT, KAPPA, NUM_PARTICLES,
        variant=VARIANT, quadrature_degree=NOISE_QUADRATURE_DEGREE,
        seed=SEED,
    )

    rho0 = initial_density(x)
    rho0_h = projected_dg_initial(mesh, system.V, rho0)
    initial_l2_error = math.sqrt(float(assemble(
        (rho0_h - rho0)**2 * dx(degree=16)
    )))
    initial_mass_error = abs(float(assemble(rho0_h * dx)) - 1.0)

    # Reuses the same factored backward-Euler matrix as the stochastic solves.
    heat_coefficients = system.heat_final(rho0_h, nsteps)
    weights = np.stack([observable_dual_vector(system.V, o.expression(x))
                        for o in OBSERVABLES])
    if weights.shape != (len(OBSERVABLES), len(heat_coefficients)):
        raise ValueError("Observable load-vector size mismatch")

    setup_seconds = perf_counter() - start_time
    mc_start = perf_counter()
    statistics = RunningStatistics(len(OBSERVABLES))
    for index in range(start, stop):
        # Seeding by global realisation index makes results reproducible and
        # independent of worker count and work allocation.
        seed = np.random.SeedSequence([SEED, index])
        rho_final = system.dk_final(rho0_h, nsteps, seed)
        difference = rho_final.dat.data_ro - heat_coefficients
        values = weights @ difference
        squared = NUM_PARTICLES * values**2
        statistics.update(squared)

    mc_seconds = perf_counter() - mc_start
    final_mass_error = abs(float(assemble(system.rho * dx)) - 1.0)
    elapsed = perf_counter() - start_time
    print(
        f"Worker {worker_id}: {stop-start} realisations, "
        f"setup={setup_seconds:.2f}s, "
        f"MC={mc_seconds:.2f}s, "
        f"total={elapsed:.2f}s",
        flush=True,
    )
    return statistics, initial_l2_error, initial_mass_error, final_mass_error, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nx", type=int, help="number of periodic mesh elements")
    nx = parser.parse_args().nx

    if nx < 2 or DEGREE not in (1, 2) or REALISATIONS < 1:
        raise ValueError("Require nx>=2, DEGREE in (1,2), REALISATIONS>=1")
    if DT <= 0 or T_FINAL <= 0 or KAPPA <= 0 or NUM_PARTICLES < 1:
        raise ValueError("Invalid timestep, final time, kappa, or particle count")
    if not OBSERVABLES or len({o.name for o in OBSERVABLES}) != len(OBSERVABLES):
        raise ValueError("Provide observables with unique names")
    nsteps = round(T_FINAL / DT)
    if not np.isclose(nsteps * DT, T_FINAL, rtol=0, atol=1e-12):
        raise ValueError("T_FINAL must be an integer multiple of DT")
    if PETSc.COMM_WORLD.getSize() != 1:
        raise RuntimeError("Use one MPI task, e.g. SLURM --ntasks=1")

    workers = available_workers()
    print(f"DG(p={DEGREE}), nx={nx}, h={LENGTH/nx:.8g}, "
          f"N={NUM_PARTICLES}, runs={REALISATIONS}, workers={workers}", flush=True)
    print(f"dt={DT}, T={T_FINAL}, kappa={KAPPA}, steps={nsteps}, seed={SEED}",
          flush=True)
    print(f"Method: SIPDG, penalty={SIP_PENALTY}, noise gradient=DG(p-1) full", flush=True)
    tasks = [
        (i, i*REALISATIONS//workers, (i+1)*REALISATIONS//workers, nx, nsteps)
        for i in range(workers)
    ]
    started = perf_counter()
    if workers == 1:
        results = [run_worker(*tasks[0])]
    else:
        # Do not use `with Pool`: its __exit__ calls terminate(), causing
        # PETSc signal-15 messages even after workers finish successfully.
        pool = mp.get_context("spawn").Pool(workers)
        try:
            results = pool.starmap(run_worker, tasks)
        except BaseException:
            pool.terminate()
            pool.join()
            raise
        else:
            pool.close()
            pool.join()

    statistics = RunningStatistics(len(OBSERVABLES))
    for result in results:
        statistics.merge(result[0])
    if statistics.count != REALISATIONS or not np.isfinite(statistics.mean).all():
        raise RuntimeError("Monte Carlo output incomplete or non-finite")

    print(f"Wall time: {perf_counter() - started:.1f} s")
    print(f"Worker time sum: {sum(r[4] for r in results):.1f} s")
    print(f"Initial L2 error: {max(r[1] for r in results):.8g}; "
          f"mass error: {max(r[2] for r in results):.3g}")
    print(f"Final mass error (last sample per worker): "
          f"{max(r[3] for r in results):.3g}")

    for k, o in enumerate(OBSERVABLES):
        mean = float(statistics.mean[k])
        sd = (math.sqrt(max(statistics.m2[k], 0.0) / (REALISATIONS - 1))
              if REALISATIONS > 1 else float("nan"))
        se = sd / np.sqrt(REALISATIONS)
        error = (mean - o.particle_reference
                 if o.particle_reference is not None else None)
        print(f"{o.name}:")
        print(f"  DK second moment: {mean:.12g}")
        print(f"  sample std: {sd:.12g}; SE: {se:.12g}; "
              f"95% CI: [{mean - 1.96*se:.12g}, {mean + 1.96*se:.12g}]")
        print(f"  minimum: {statistics.minimum[k]:.12g}; "
              f"maximum: {statistics.maximum[k]:.12g}")
        print(f"  particle reference: {o.particle_reference}; "
              f"signed error: {error}; "
              f"absolute weak error: {abs(error) if error is not None else None}")
    print("Completed.", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()

