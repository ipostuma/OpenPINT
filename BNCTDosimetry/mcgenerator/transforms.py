"""Rigid transform helpers for Monte Carlo geometry positioning."""

from __future__ import annotations

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector with the same direction as *vector*."""
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("cannot normalize a zero-length vector")
    return vector / norm


def rotation_x(angle_rad: float) -> np.ndarray:
    """Return a right-handed rotation matrix around the X axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=float,
    )


def rotation_y(angle_rad: float) -> np.ndarray:
    """Return a right-handed rotation matrix around the Y axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=float,
    )


def rotation_z(angle_rad: float) -> np.ndarray:
    """Return a right-handed rotation matrix around the Z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def skew_from_axis(axis: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric cross-product matrix for a 3D axis."""
    axis = np.asarray(axis, dtype=float)
    return np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=float,
    )


def rotation_from_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the rotation matrix that aligns *source* with *target*."""
    source = normalize(source)
    target = normalize(target)

    cross = np.cross(source, target)
    dot = np.dot(source, target)
    sin_angle = np.linalg.norm(cross)

    if sin_angle < 1e-12 and dot > 0.0:
        return np.eye(3, dtype=float)

    if sin_angle < 1e-12 and dot < 0.0:
        fallback = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(np.dot(source, fallback)) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=float)
        axis = normalize(np.cross(source, fallback))
        skew = skew_from_axis(axis)
        return np.eye(3, dtype=float) + 2.0 * (skew @ skew)

    axis = cross / sin_angle
    skew = skew_from_axis(axis)
    return (
        np.eye(3, dtype=float)
        + sin_angle * skew
        + (1.0 - dot) * (skew @ skew)
    )


def rotate_about_center(point: np.ndarray, center: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate *point* around *center* using a 3x3 rotation matrix."""
    point = np.asarray(point, dtype=float)
    center = np.asarray(center, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    return center + rotation @ (point - center)


def rotation_matrix_to_axis_angle(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the unit axis and angle in radians for a rotation matrix."""
    rotation = np.asarray(rotation, dtype=float)
    cos_theta = (np.trace(rotation) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if np.isclose(theta, 0.0):
        return np.array([0.0, 0.0, 1.0], dtype=float), 0.0

    if np.isclose(theta, np.pi):
        axis_matrix = (rotation + np.eye(3, dtype=float)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(axis_matrix), 0.0))
        if rotation[0, 1] < 0.0:
            axis[1] = -axis[1]
        if rotation[0, 2] < 0.0:
            axis[2] = -axis[2]
        return normalize(axis), theta

    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=float,
    ) / (2.0 * np.sin(theta))
    return normalize(axis), theta


def is_rotation_matrix(rotation: np.ndarray, atol: float = 1e-8) -> bool:
    """Return True when *rotation* is orthonormal with determinant +1."""
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3):
        return False
    identity = np.eye(3, dtype=float)
    return (
        np.allclose(rotation.T @ rotation, identity, atol=atol)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=atol)
    )
