"""
FOLLOWING THE SAME STRUCTURE AS LandmarksBuilder1010,
Module for constructing the 10-5-system on the scalp surface from 10-10"""

###copied from LandmarksBuilder1010 and modified
"""Module for constructing the 10-10-system on the scalp surface."""

import warnings

import numpy as np
import vtk
import vtk.util.numpy_support as vnp
import xarray as xr
import pyvista as pv

import cedalion.vis.blocks as vbx

from cedalion.dataclasses import (
    Surface,
    TrimeshSurface,
    VTKSurface,
    validate_schemas,
    PointType,
)
from cedalion.typing import LabeledPoints


def normalize_landmarks_labels(geo3d: LabeledPoints) -> LabeledPoints:
    """Normalize landmark labels to canonical names.

    Maps commonly used alternative landmark names and capitalizations to canonical
    names.

    When multiple labels normalize to the same canonical name:
    - If the canonical name already exists, alternative forms are not altered.
    - If multiple alternatives exist without the canonical form, a ValueError is
      raised and the user must resolve the ambiguity.

    Args:
        geo3d: LabeledPoints with potentially non-canonical landmark names.

    Returns:
        LabeledPoints with normalized landmark labels.
    """
    if len(geo3d.label) == 0:
        return geo3d

    label_mapping = {
        "Nz": {"nz", "nasion", "nas"},
        "Iz": {"iz", "inion", "ini"},
        "LPA": {"lpa", "lpa_l", "left ear", "le", "left", "l"},
        "RPA": {"rpa", "rpa_r", "right ear", "re", "right", "r"},
        "Cz": {"cz", "vertex"},
    }

    # reverse mapping from aliases to canoncial
    label_mapping_r = {v: k for k, vs in label_mapping.items() for v in vs}

    labels_to_rename = {}

    for lbl in geo3d.label.values:
        lbl_lower = lbl.lower()
        if lbl_lower in label_mapping_r:
            canonical = label_mapping_r[lbl_lower]

            if canonical not in geo3d.label.values:
                labels_to_rename[lbl] = canonical

    geo3d_renamed = geo3d.points.rename(labels_to_rename)

    if len(set(geo3d_renamed.label.values)) != geo3d_renamed.sizes["label"]:
        raise ValueError(
            "During landmark label normalization, multiple landmarks were "
            "mapped to the same name. Please resolve this ambiguity manually."
        )

    return geo3d_renamed


def _sort_line_points(start_point: np.ndarray, points: np.ndarray):
    sorted_indices = []
    sorted_distances = []
    indices = list(range(len(points)))

    current_point = start_point
    for i in range(len(points)):
        dists = np.linalg.norm(points[indices] - current_point, axis=1)
        assert len(dists) == len(indices)
        closest_point_dists_index = np.argmin(dists)
        closest_point_points_index = indices.pop(closest_point_dists_index)
        sorted_indices.append(closest_point_points_index)
        sorted_distances.append(dists[closest_point_dists_index])
        current_point = points[closest_point_points_index]

    assert len(set(sorted_indices)) == len(points)

    cumulative_distance = np.cumsum(sorted_distances)
    cumulative_distance /= cumulative_distance[-1]

    return points[sorted_indices], cumulative_distance


def _intersect_mesh_with_triangle(
    vtk_mesh: vtk.vtkPolyData,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    select: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Find the line along the mesh through three points.

    Construct a line on a surface meshe from p0 through p1 to p2. To that end the
    mesh is intersected with a plane defined by the triangle (p0,p1,p2). Only points
    above the p0-p2-line are kept.

    Args:
        vtk_mesh: the mesh to intersect
        p0: 3D point
        p1: 3D point
        p2: 3D point
        select: array of percentage distances along the line that define the selected
            points

    Returns:
        points: array of `points` along the constructed line
        dists: an array of distances for each item in points
        indices: if `select` is not None, this array contains the position of the
            corresponding points in `points`.
    """
    p0p2 = p2 - p0
    origin = p0 + 0.5 * p0p2

    normal_cut = np.cross(p0p2, p1 - p0)
    normal_clip = np.cross(normal_cut, p0p2)

    plane_cut = vtk.vtkPlane()
    plane_cut.SetOrigin(*origin)
    plane_cut.SetNormal(*normal_cut)

    plane_clip = vtk.vtkPlane()
    plane_clip.SetOrigin(*origin)
    plane_clip.SetNormal(*normal_clip)

    # cut through the mesh to get a closed line
    cut = vtk.vtkCutter()
    cut.SetCutFunction(plane_cut)
    cut.SetInputData(vtk_mesh)
    cut.Update()

    # clip the line to the area above p0-p2
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(cut.GetOutput())
    clip.SetClipFunction(plane_clip)
    clip.Update()

    strip = vtk.vtkStripper()
    strip.SetInputData(clip.GetOutput())
    strip.Update()

    # fit a spline through the points and get equidistant points
    spline = vtk.vtkSplineFilter()
    spline.SetInputData(strip.GetOutput())
    spline.SetSubdivideToLength()
    spline.SetLength(0.5)  # FIXME assume mm here
    spline.Update()

    result = spline.GetOutput()
    points = vnp.vtk_to_numpy(result.GetPoints().GetData())

    # sort points in increasing distance from p0
    points, dists = _sort_line_points(p0, points)

    # find selected point indices along line
    if select is not None:
        indices = [np.searchsorted(dists, sel) for sel in select]
    else:
        indices = None

    points = np.copy(points)

    return points, dists, indices


class LandmarksBuilder105:
    """Construct the 10-10-system on scalp surface based on :cite:t:`Oostenveld2001`.

    Attributes:
        scalp_surface (Surface): a triangle-mesh representing the scalp
        landmarks_mm (LabeledPoints): positions of all 10-10 landmarks in mm
        vtk_mesh (vtk.vtkPolyData): the scalp surface as a VTK mesh
        lines (List[np.ndarray]): points along the lines connecting the landmarks
    """

    @validate_schemas
    def __init__(self, scalp_surface: Surface, landmarks: LabeledPoints):
        """Initialize the LandmarksBuilder1010.

        Args:
            scalp_surface (Surface): a triangle-mesh representing the scalp
            landmarks (LabeledPoints): positions of "Nz", "Iz", "LPA", "RPA"
        """
        if isinstance(scalp_surface, TrimeshSurface):
            scalp_surface = VTKSurface.from_trimeshsurface(scalp_surface)

        self.scalp_surface = scalp_surface

        required_landmarks = ["Nz", "Iz", "LPA", "RPA"]
        for label in required_landmarks:
            assert label in landmarks.label, f"missing necessary fiducial {label}"

        # ignore existing landmarks, keep only fiducials
        landmarks = landmarks.sel(
            label=landmarks.label.isin(["Nz", "Iz", "LPA", "RPA", "Cz"])
        )

        self.landmarks_mm = landmarks.pint.to("mm").pint.dequantify()

        self.vtk_mesh = self.scalp_surface.mesh

        self.lines = []

    def _estimate_cranial_vertex_by_height(self):
        """Find the highest point of the skull."""
        # FIXME: this only works for coordinate systems with z-axis oriented
        # superior like in RAS or ALS coordinate systems!
        # determine z-direction through the cross-product of (RPA-LPA) and (Nz-Iz)

        vertices = vnp.vtk_to_numpy(self.vtk_mesh.GetPoints().GetData())
        highest_vertices = vertices[vertices[:, 2] == vertices[:, 2].max()]

        # there may be serveral vertices with the same z-coordinate -> average
        return highest_vertices.mean(axis=0)

    def _estimate_cranial_vertex_from_lines(self):
        """Estimate the cranial vertex by intersecting lines through the head."""
        if "Cz" in self.landmarks_mm.label:
            cz1 = self.landmarks_mm.loc["Cz"].values
            self.landmarks_mm = self.landmarks_mm.drop_sel(label='Cz')
        else:
            cz1 = self._estimate_cranial_vertex_by_height()

        points_a, dists_a, indices = _intersect_mesh_with_triangle(
            self.vtk_mesh,
            self.landmarks_mm.loc["Nz"].values,
            cz1,
            self.landmarks_mm.loc["Iz"].values,
            select=[0.5],
        )

        cz2 = points_a[indices[0]]

        points_r, dists_r, _ = _intersect_mesh_with_triangle(
            self.vtk_mesh,
            self.landmarks_mm.loc["LPA"].values,
            cz2,
            self.landmarks_mm.loc["RPA"].values,
        )

        candidates_r = points_r[(0.4 <= dists_r) & (dists_r <= 0.6)]
        candidates_a = points_a[(0.4 <= dists_a) & (dists_a <= 0.6)]

        # find smallest distance between candidate points
        dists = np.linalg.norm(
            (candidates_r[:, None, :] - candidates_a[None, :, :]), axis=2
        )
        idx_r, idx_a = np.unravel_index(np.argmin(dists), dists.shape)

        # average between the two closest points
        cz2 = np.vstack((candidates_r[idx_r], candidates_a[idx_a])).mean(axis=0)

        return cz2

    def _add_landmarks_along_line(
        self, triangle_labels: list[str], labels: list[str], dists: list[float]
    ):
        """Add landmarks along a line defined by three landmarks.

        Args:
            triangle_labels: Labels of the three landmarks defining the line
            labels: Labels for the new landmarks
            dists: Distances along the line in percent where the new landmarks should
                be placed.
        """
        assert len(triangle_labels) == 3
        assert len(labels) == len(dists)
        assert all([label in self.landmarks_mm.label for label in triangle_labels])

        points, _, indices = _intersect_mesh_with_triangle(
            self.vtk_mesh,
            self.landmarks_mm.loc[triangle_labels[0]].values,
            self.landmarks_mm.loc[triangle_labels[1]].values,
            self.landmarks_mm.loc[triangle_labels[2]].values,
            select=dists,
        )

        crs = self.landmarks_mm.points.crs

        tmp = xr.DataArray(
            points[indices],
            dims=["label", crs],
            coords={
                "label": ("label", labels),
                "type": ("label", [PointType.LANDMARK] * len(labels)),
            },
            attrs={"units": "mm"},
        )

        # Update Cz to match the whole 10-10 system and not stick with the old
        # (potentially inaccurate) value
        if 'Cz' in labels:
            self.landmarks_mm = self.landmarks_mm.drop_sel(label='Cz')

        self.landmarks_mm = xr.concat((self.landmarks_mm, tmp), dim="label")

        # add all points to allow plotting the lines
        self.lines.append(points)

    def build(self):
        """Construct the 10-10-system on the scalp surface."""
        warnings.warn("WIP: distance calculation around ears")

        cz = self._estimate_cranial_vertex_from_lines()

        self.landmarks_mm = self.landmarks_mm.points.add("Cz", cz, PointType.LANDMARK)

        for _ in range(5): # converge usually after 2-4 iterations
            self._add_landmarks_along_line(["LPA", "Cz", "RPA"], ["Cz"], [0.5])
            self._add_landmarks_along_line(["Nz", "Cz", "Iz"], ["Cz"], [0.5])

        self._add_landmarks_along_line(["LPA", "Cz", "RPA"], ["T7", "T8"], [0.1, 0.9])

        self._add_landmarks_along_line(
            ["Nz", "Cz", "Iz"],
            ["Fpz", "AFz", "Fz", "FCz", "CPz", "Pz", "POz", "Oz"],
            [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        )

        self._add_landmarks_along_line(
            ["Fpz", "T7", "Oz"],
            ["Fp1", "AF7", "F7", "FT7", "TP7", "P7", "PO7", "O1"],
            [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        )

        self._add_landmarks_along_line(
            ["Fpz", "T8", "Oz"],
            ["Fp2", "AF8", "F8", "FT8", "TP8", "P8", "PO8", "O2"],
            [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        )

        self._add_landmarks_along_line(
            ["T7", "Cz", "T8"],
            ["C5", "C3", "C1", "C2", "C4", "C6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["FT7", "FCz", "FT8"],
            ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["F7", "Fz", "F8"],
            ["F5", "F3", "F1", "F2", "F4", "F6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["AF7", "AFz", "AF8"],
            ["AF5", "AF3", "AF1", "AF2", "AF4", "AF6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["TP7", "CPz", "TP8"],
            ["CP5", "CP3", "CP1", "CP2", "CP4", "CP6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["P7", "Pz", "P8"],
            ["P5", "P3", "P1", "P2", "P4", "P6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        self._add_landmarks_along_line(
            ["PO7", "POz", "PO8"],
            ["PO5", "PO3", "PO1", "PO2", "PO4", "PO6"],
            [1 / 8, 2 / 8, 3 / 8, 5 / 8, 6 / 8, 7 / 8],
        )

        # 10-5 midline labels (in order):
        midline_labels_105 = [
            "AFpz", "AFFz", "FFCz", "FCCz", "CCPz", "CPPz", "PPOz", "POOz"
        ]
        # Fractions for 10-5 midline points (midpoints between 10-10 anchors):
        midline_fractions_105 = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

        # Add the new 10-5 midline points
        self._add_landmarks_along_line(
            ["Nz", "Cz", "Iz"],
            midline_labels_105,
            midline_fractions_105
        )
        # left semi-circle
        #recheck names
        self._add_landmarks_along_line(
            ["Fpz", "T7", "Oz"],
            ["Fp1h", "AFp7", "AFF7", "FFT7", "FTT7", "TTP7", "TPP7", "PPO7", "POO7", "O1h"],
            [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
        )

        # right semi-circle
        self._add_landmarks_along_line(
            ["Fpz", "T8", "Oz"],
            ["Fp2h", "AFp8", "AFF8", "FFT8", "FTT8", "TTP8", "TPP8", "PPO8", "POO8", "O2h"],
            [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
        )
        # center
        self._add_landmarks_along_line(
            ["T7", "Cz", "T8"],
            ["T7h", "C5h", "C3h", "C1h", "C2h", "C4h", "C6h", "T8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        
        # 1010 lines midpoints
        self._add_landmarks_along_line(
            ["FT7", "FCz", "FT8"],
            ["FT7h","FC5h", "FC3h", "FC1h", "FC2h", "FC4h", "FC6h", "FT8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["F7", "Fz", "F8"],
            ["F7h", "F5h", "F3h", "F1h", "F2h", "F4h", "F6h", "F8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["AF7", "AFz", "AF8"],
            ["AF7h", "AF5h", "AF3h", "AF1h", "AF2h", "AF4h", "AF6h", "AF8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["TP7", "CPz", "TP8"],
            ["TP7h", "CP5h", "CP3h", "CP1h", "CP2h", "CP4h", "CP6h", "TP8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["P7", "Pz", "P8"],
            ["P7h", "P5h", "P3h", "P1h", "P2h", "P4h", "P6h", "P8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["PO7", "POz", "PO8"],
            ["PO7h", "PO5h", "PO3h", "PO1h", "PO2h", "PO4h", "PO6h", "PO8h"],
            [1 / 16, 3 / 16, 5 / 16, 7 / 16, 9 / 16, 11 / 16, 13 / 16, 15 / 16],
        )
        #new 105 lines
        self._add_landmarks_along_line(
            ["AFp7", "AFpz", "AFp8"],
            ["AFp7h", "AFp5", "AFp5h", "AFp3", "AFp3h", "AFp1", "AFp1h", "AFp2", "AFp2h", "AFp4", "AFp4h", "AFp6", "AFp6h", "AFp8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["AFF7", "AFFz", "AFF8"],
            ["AFF7h", "AFF5", "AFF5h", "AFF3", "AFF3h", "AFF1", "AFF1h", "AFF2", "AFF2h", "AFF4", "AFF4h", "AFF6", "AFF6h", "AFF8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["FFT7", "FFCz", "FFT8"],
            ["FFT7h", "FFT5", "FFT5h", "FFT3", "FFT3h", "FFT1", "FFT1h", "FFT2", "FFT2h", "FFT4", "FFT4h", "FFT6", "FFT6h", "FFT8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["FTT7", "FCCz", "FTT8"],
            ["FTT7h", "FTT5", "FTT5h", "FTT3", "FTT3h", "FTT1", "FTT1h", "FTT2", "FTT2h", "FTT4", "FTT4h", "FTT6", "FTT6h", "FTT8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["TTP7", "CCPz", "TTP8"],
            ["TTP7h", "TTP5", "TTP5h", "TTP3", "TTP3h", "TTP1", "TTP1h", "TTP2", "TTP2h", "TTP4", "TTP4h", "TTP6", "TTP6h", "TTP8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["TPP7", "CPPz", "TPP8"],
            ["TPP7h", "TPP5", "TPP5h", "TPP3", "TPP3h", "TPP1", "TPP1h", "TPP2", "TPP2h", "TPP4", "TPP4h", "TPP6", "TPP6h", "TPP8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        self._add_landmarks_along_line(
            ["PPO7", "PPOz", "PPO8"],
            ["PPO7h", "PPO5", "PPO5h", "PPO3", "PPO3h", "PPO1", "PPO1h", "PPO2", "PPO2h", "PPO4", "PPO4h", "PPO6", "PPO6h", "PPO8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )
        #do we actually have halfway points here?
        self._add_landmarks_along_line(
            ["POO7", "POOz", "POO8"],
            ["POO7h", "POO5", "POO5h", "POO3", "POO3h", "POO1", "POO1h", "POO2", "POO2h", "POO4", "POO4h", "POO6", "POO6h", "POO8h"],
            [1 / 16, 2 / 16, 3 / 16, 4 / 16, 5 / 16, 6 / 16, 7 / 16, 9 / 16, 10 / 16, 11 / 16, 12 / 16, 13 / 16, 14 / 16, 15 / 16],
        )

        return self.landmarks_mm.pint.quantify()

    def plot(self):
        """Plot scalp surface with landmarks."""
        plt = pv.Plotter()
        vbx.plot_surface(plt, self.scalp_surface)
        vbx.plot_labeled_points(plt, self.landmarks_mm.pint.quantify())

        for points in self.lines:
            lines = pv.MultipleLines(points)
            plt.add_mesh(lines, color="m", smooth_shading=True)

        plt.show()


def order_ref_points_6(landmarks: xr.DataArray, twoPoints: str) -> xr.DataArray:
    """Reorder a set of six landmarks based on spatial relationships and give labels.

    Args:
        landmarks (xr.DataArray): coordinates for six landmark points
        twoPoints (str): two reference points ('Nz' or 'Iz') for orientation.

    Returns:
        xr.DataArray: the landmarks ordered as "Nz", "Iz", "RPA", "LPA", "Cz"
    """

    # Validate input parameters
    if len(landmarks.label) != 6 or twoPoints not in ["Nz", "Iz"]:
        raise ValueError("Invalid input parameters")

    outReference = landmarks.values  # Extract the numerical values for computation

    # Compute pairwise distances efficiently
    distances = np.linalg.norm(
        outReference[:, np.newaxis, :] - outReference[np.newaxis, :, :], axis=2
    )
    np.fill_diagonal(distances, np.inf)  # Ignore self-distances by setting them to inf

    # Find two closest points
    close1, close2 = np.unravel_index(np.argmin(distances), distances.shape)

    # Reset distances for closest points to find the opposite
    distances[range(len(outReference)), range(len(outReference))] = 0
    opposite = np.argmax(distances[close1])

    # Determine Cz as the point closest to the plane defined by
    # close1, close2, and opposite
    v1, v2 = (
        outReference[close1] - outReference[opposite],
        outReference[close2] - outReference[opposite],
    )
    cp = np.cross(v1, v2)
    d = np.dot(cp, outReference[close1])
    plane_distances = np.abs(np.dot(outReference, cp) - d) / np.linalg.norm(cp)
    plane_distances[[close1, close2, opposite]] = np.inf
    Cz = np.argmin(plane_distances)

    # Determine Nz and Iz based on the given 'twoPoints' label
    Nz, Iz = (close1, opposite) if twoPoints == "Nz" else (opposite, close1)

    # Determine Rpa and Lpa
    remaining = set(range(6)) - {close1, close2, opposite, Cz}
    cr = np.cross(
        outReference[Nz] - outReference[Cz], outReference[Iz] - outReference[Cz]
    )
    cr /= np.linalg.norm(cr)
    sorted_remaining = sorted(
        remaining, key=lambda x: np.dot(cr, outReference[x] - outReference[Cz])
    )

    # Assuming the first is Lpa and the second is Rpa based on sorting
    Rpa, Lpa = sorted_remaining[0], sorted_remaining[1]

    # Creating the ordered DataArray for output
    ordered_indices = [Nz, Iz, Rpa, Lpa, Cz]
    ordered_landmarks = landmarks.isel(label=ordered_indices)

    # Updating labels to reflect the new order
    new_labels = ["Nz", "Iz", "RPA", "LPA", "Cz"]
    ordered_landmarks["label"] = new_labels

    return ordered_landmarks