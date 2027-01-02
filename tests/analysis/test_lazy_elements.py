"""Tests that the ``Tri6`` objects are only built when they are asked for."""

from __future__ import annotations

import copy
import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest

from sectionproperties.analysis.fea import Tri6
from sectionproperties.analysis.section import MaterialGroup, Section
from sectionproperties.pre import Material
from sectionproperties.pre.library import rectangular_section

if TYPE_CHECKING:
    from collections.abc import Callable

STEEL = Material(
    name="Steel",
    elastic_modulus=200e3,
    poissons_ratio=0.3,
    density=7.85e-6,
    yield_strength=250,
    color="grey",
)
TIMBER = Material(
    name="Timber",
    elastic_modulus=8e3,
    poissons_ratio=0.35,
    density=6.5e-7,
    yield_strength=20,
    color="burlywood",
)


def composite_section() -> Section:
    """Builds a small meshed section with two materials."""
    bottom = rectangular_section(d=50, b=100, material=STEEL)
    top = rectangular_section(d=100, b=100, material=TIMBER).shift_section(y_offset=50)
    geom = bottom + top
    geom.create_mesh(mesh_sizes=[20.0, 20.0])

    return Section(geometry=geom)


def pickle_round_trip(section: Section) -> Section:
    """Pickles and unpickles a section."""
    return pickle.loads(pickle.dumps(section))  # noqa: S301


def test_analyses_do_not_build_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that neither the analyses nor the stress results create a ``Tri6``."""
    created: list[int] = []
    original = Tri6.__init__

    def counting_init(self: Tri6, *args: object, **kwargs: object) -> None:
        created.append(1)
        original(self, *args, **kwargs)  # pyright: ignore [reportArgumentType]

    monkeypatch.setattr(Tri6, "__init__", counting_init)

    sec = composite_section()
    sec.calculate_geometric_properties()
    sec.calculate_warping_properties()
    post = sec.calculate_stress(n=1e3, vx=1e3, vy=1e3, mxx=1e6, myy=1e6, mzz=1e5)
    stresses = post.get_stress()

    assert len(stresses) == 2
    assert not created

    assert len(sec.elements) == sec.num_elements
    assert len(created) == sec.num_elements


def test_material_groups_list_their_elements() -> None:
    """Tests that a material group holds the elements of its material, by id."""
    sec = composite_section()
    groups = sec.material_groups

    assert [group.material for group in groups] == [STEEL, TIMBER]
    assert sum(len(group.el_ids) for group in groups) == sec.num_elements

    for group in groups:
        assert [el.el_id for el in group.elements] == group.el_ids
        assert all(el.material == group.material for el in group.elements)
        assert all(el is sec.elements[el.el_id] for el in group.elements)


@pytest.mark.parametrize("read_copy_first", [True, False])
def test_stress_post_groups_share_the_section_elements(read_copy_first: bool) -> None:
    """Tests that the groups of a stress result share the lists of the section.

    Args:
        read_copy_first: If True, the elements are first read from the stress result
    """
    sec = composite_section()
    sec.calculate_geometric_properties()
    post = sec.calculate_stress(n=1e3)

    for group, section_group in zip(
        post.material_groups, sec.material_groups, strict=True
    ):
        first, second = (
            (group, section_group) if read_copy_first else (section_group, group)
        )

        assert first.elements is second.elements
        assert group.el_ids is section_group.el_ids
        assert all(el is sec.elements[el.el_id] for el in group.elements)


def test_add_element_after_stress_post_reaches_both_groups() -> None:
    """Tests that an element added to a group also shows in its stress result copy."""
    sec = composite_section()
    sec.calculate_geometric_properties()
    post = sec.calculate_stress(n=1e3)

    section_group = sec.material_groups[0]
    post_group = post.material_groups[0]
    element = sec.elements[sec.material_groups[1].el_ids[0]]
    section_group.add_element(element=element)

    for group in (section_group, post_group):
        assert group.elements[-1] is element
        assert [el.el_id for el in group.elements] == group.el_ids


def test_group_equality_ignores_whether_elements_are_built() -> None:
    """Tests that reading the elements of a group does not change what it equals."""
    built = composite_section().material_groups[0]
    not_built = composite_section().material_groups[0]
    not_built.stress_result = built.stress_result

    assert len(built.elements) == len(built.el_ids)
    assert built == not_built


@pytest.mark.parametrize("duplicate", [copy.deepcopy, pickle_round_trip])
def test_copied_section_groups_use_the_elements_of_the_copy(
    duplicate: Callable[[Section], Section],
) -> None:
    """Tests that the groups of a copied or unpickled section follow that section.

    Args:
        duplicate: Function that returns a copy of a section
    """
    sec = composite_section()
    other = duplicate(sec)

    for group in other.material_groups:
        assert [el.el_id for el in group.elements] == group.el_ids
        assert all(el is other.elements[el.el_id] for el in group.elements)

    assert other.elements[0] is not sec.elements[0]


@pytest.mark.parametrize("read_groups_first", [True, False])
def test_shallow_copy_groups_use_the_elements_of_the_copy(
    read_groups_first: bool,
) -> None:
    """Tests a shallow copy that is made before anything is built.

    Args:
        read_groups_first: If True, the groups are read before the elements
    """
    sec = composite_section()
    other = copy.copy(sec)

    for section in (sec, other):
        if read_groups_first:
            in_groups = [
                el for group in section.material_groups for el in group.elements
            ]
            elements = section.elements
        else:
            elements = section.elements
            in_groups = [
                el for group in section.material_groups for el in group.elements
            ]

        assert len(in_groups) == section.num_elements
        assert all(el is elements[el.el_id] for el in in_groups)

    assert other.elements[0] is not sec.elements[0]


def test_material_group_add_element() -> None:
    """Tests that elements can still be added to a group one by one."""
    sec = composite_section()
    element = sec.elements[3]

    group = MaterialGroup(num_nodes=sec.num_nodes, material=element.material)
    group.add_element(element=element)

    assert group.elements == [element]
    assert group.el_ids == [3]


def test_local_coord_maps_the_vertices() -> None:
    """Tests the global to local mapping, which is set up on first use."""
    sec = composite_section()
    element = sec.elements[0]

    for idx, expected in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        x, y = element.coords[:, idx]
        local = element.local_coord(p=(float(x), float(y)))
        assert np.allclose(local, expected, atol=1e-12)
