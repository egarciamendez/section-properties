.. _label-installation:

Installation
============

These instructions will get you a copy of ``sectionproperties`` up and running on your
machine. You will need a working copy of python 3.11, 3.12, 3.13, or 3.14 to get started.

Installing ``sectionproperties``
--------------------------------

``sectionproperties`` uses `shapely <https://github.com/shapely/shapely>`_ to prepare
the cross-section geometry and `CyTriangle <https://github.com/m-clare/cytriangle>`_ to
efficiently generate a conforming triangular mesh.
`numpy <https://github.com/numpy/numpy>`_ and `scipy <https://github.com/scipy/scipy>`_
are used to aid finite element computations, while
`matplotlib <https://github.com/matplotlib/matplotlib>`_ and
`rich <https://github.com/Textualize/rich>`_ are used for post-processing.

``sectionproperties`` and all of its dependencies can be installed through the python
package index:

.. code-block:: shell

    pip install sectionproperties

Installing ``Numba``
--------------------

``Numba`` translates a subset of Python and NumPy code into fast machine code, allowing
algorithms to approach the speeds of C. The geometric, warping and stress analyses are
vectorised with ``NumPy`` and are not compiled by
`numba <https://github.com/numba/numba>`_. It still compiles a few element functions,
mainly those behind ``get_stress_at_points`` and the plastic analysis. You can install
``numba`` alongside ``sectionproperties`` with:

.. code-block:: shell

    pip install sectionproperties[numba]

Installing ``PARDISO`` Solver
-----------------------------

The warping analysis solves a sparse system of equations. By default this is done with
``SuperLU``, the sparse solver in ``scipy``. It needs no extra package and is enough for
the meshes of typical cross-sections.

``PARDISO`` (see `pypardiso <https://github.com/haasad/PyPardisoProject>`_) is an
alternative for large meshes. When it is installed, it solves the warping analysis of
meshes with 100 000 nodes or more. Smaller meshes are still solved with ``SuperLU``,
because there ``PARDISO`` gains little and is slower on some processors. How much time
it saves on a large mesh depends on the shape of the section. As an indication, the
warping analysis of a solid section is roughly twice as fast at 200 000 nodes and
several times faster at 400 000 nodes. For a thin-walled section the two solvers take
about the same time at 100 000 nodes, and ``PARDISO`` is about 1.3 times faster at
400 000 nodes. The other steps of an analysis take the same time with either solver.

``PARDISO`` requires the ``MKL`` library, which takes a lot of disk space and is only
available for Linux and Windows systems. If you analyse meshes of this size and do not
have a disk space constraint, you can install the ``PARDISO`` solver with:

.. code-block:: shell

    pip install sectionproperties[pardiso]

Installing CAD Modules
----------------------

The dependencies used to import from ``.dxf`` and ``.3dm`` (rhino) files are not
included by default in the base installation.
`cad-to-shapely <https://github.com/aegis1980/cad-to-shapely>`_ is used to import
``.dxf`` files, while
`rhino-shapely-interop <https://github.com/normanrichardson/rhino_shapely_interop>`_ is
used to import ``.3dm`` files. Note that the ``rhino`` dependencies are not yet
supported for python 3.14 and so can only be installed for 3.13 and lower.

To install ``sectionproperties`` with the above functionality, use the ``dxf`` and/or
``rhino`` options:

.. code-block:: shell

    pip install sectionproperties[dxf]
    pip install sectionproperties[rhino]
