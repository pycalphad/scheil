=============
Release Notes
=============

0.4.0 (2026-12-26)
==================

Improvements
------------

* Support the new solver core of PyCalphad 0.13 that refines the compositions of the phases at each equilibrium. scheil no longer adds points near the equilibrium site fractions at each temperature step (adaptive sampling) because PyCalphad 0.13 finds the equilibrium compositions without these points. Without adaptive sampling, Scheil solidification simulations are 1.5-1.8x faster and equilibrium solidification simulations are 1.7-2x faster (:user:`bocklund` - :issue:`67`)
* Fix the documentation build, and show the correct version of scheil in the documentation on Read the Docs (:user:`bocklund` - :issue:`48`, :issue:`49`)

Bug fixes
---------

* Fix the fraction of solid in Scheil solidification simulations when more than one solid phase forms in a temperature step, e.g. at a eutectic. The fraction of solid was too low, and the amounts of the solid phases depended on the order of the phases. Thanks to :user:`BRZ1028` for the detailed report and the suggested fix (:user:`bocklund` - :issue:`64`, :issue:`65`)
* ``simulate_scheil_solidification`` and ``simulate_equilibrium_solidification`` raise a ``ValueError`` when the liquid is not stable at the starting temperature. Previously, these simulations returned results that did not start from a liquid (:user:`bocklund` - :issue:`62`)
* Fix the ``LookupError`` from ``import scheil`` when scheil is installed from a Git URL, e.g. ``pip install git+https://github.com/pycalphad/scheil.git`` (:user:`bocklund` - :issue:`57`)
* Fix ``simulate_scheil_solidification`` raising ``KeyError: 'calc_opts'`` when ``adaptive=False`` and ``eq_kwargs`` has no ``calc_opts`` (:user:`bocklund` - :issue:`67`)

Deprecations
------------

* The ``adaptive`` argument of ``simulate_scheil_solidification`` and ``simulate_equilibrium_solidification`` is deprecated and has no effect, and passing it gives a ``DeprecationWarning``. ``scheil.utils.local_sample`` is removed (:user:`bocklund` - :issue:`67`)

Dependencies
------------

* Require PyCalphad 0.13 or later. ``import scheil`` raises an ``ImportError`` for scheil 0.3.0 with PyCalphad 0.13, because PyCalphad 0.13 removes private functions that scheil 0.3.0 imports (:user:`bocklund` - :issue:`67`)

0.3.0 (2025-11-03)
==================
* Better support for the PyCalphad Workspace API, which allows for requesting custom Workspace property outputs for both Scheil and equilibrium solidification. Note that these may require post-processing to use meaningfully. (:issue:`39`)
* Remove hardcoded print statement in Scheil solidification simulations

0.2.0 (2024-08-12)
==================

* Update for PyCalphad Workspace compatibility, introducing a new minimum version requirement of PyCalphad 0.11 (:issue:`34`)
* Generalize phase composition support to include phase composition of all solid
  phases as well as the (previously supported) liquid phase. Note that we don't
  yet support phase multiplicities, so miscibility gaps _will_ give potentially
  meaningless results. (:issue:`35`)
* Improve handling for ordered phases using the partitioned model (:issue:`24`)
* Performance and accuracy improvements by using adaptive sampling by default (:issue:`22`)
* Bug fix to prrevent double counting when step size is reduced

0.1.6 (2021-08-09)
==================

* Improve performance by building pycalphad phase records in simulations (:issue:`21`)

0.1.5 (2021-06-12)
==================

* Fix a floating point bug where equilibrium solidification could get stuck in an infinite loop after a binary search (:issue:`15`)
* Fix a bug where the disordered part of partitioned phases would not be counted as solidified solid if it became stable (:issue:`16`)

0.1.4 (2020-11-14)
==================

* Fix to PyPI distribution

0.1.3 (2020-11-14)
==================

This is a minor release containing some maintenance changes and bug fixes

* Don't automatically remove the "GAS" phase from the set of solid phases (:issue:`12`)
* Call filter_phases to remove phases that cannot exist (:issue:`11`)
* Developers: switch to GitHub Actions instead of Travis-CI

0.1.2 (2020-01-29)
==================

* Equilibrium solidification improvements
   * Make points updating adaptive
   * Convergence checking
   * Enable order-disorder deconvolution

0.1.1 (2020-01-23)
==================

* Packaging fixes
* Updated LICENSE

0.1 (2020-01-23)
==================

Initial release

* Perform Scheil-Gulliver and equilibrium solidification simulations
