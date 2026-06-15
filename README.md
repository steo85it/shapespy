# SFS processing helper functions and ASP+ISIS wrappers
[![DOI](https://zenodo.org/badge/319753409.)](https://doi.org/10.5281/zenodo.19744935)

A collection of tools and helper functions for the analysis of planetary images and topography.
 
## Disclaimer

This is scientific code in (very) ongoing development: installing and using it will be tricky, reading it can cause 
 headaches and results need to be thoroughly checked and taken with a healthy degree of mistrust!
Use it at your own risk and responsibility. 
As of this release, the code is mainly for internal use, and the release is meant for sharing insight on specific 
procedures used for https://doi.org/10.3847/PSJ/ae5b70, rather than to provide a usable library 
(i.e., you can try to use it, but you will likely fail and no dedicated support is guaranteed at this point). 
Development is ongoing to provide a more usable and documented API for internal use and possibly for sharing.

 ## Installation ##

### Set up a virtual environment and clone the repository ###

Make a new directory and clone this repository to it. Then, inside the
directory that you've just created, run `python -m venv env`. This will
create a "virtual environment", which is a useful tool that Python
provides for managing dependencies for projects. The new directory
"contains" the virtual environment.

### Activate the virtual environment ###

To activate the virtual environment, run `source env/bin/activate` from
the directory containing it. Make sure to do this before doing
anything else below.

### Getting the dependencies ###

Install the rest of the dependencies by running `pip install -r
requirements.txt`.

### Installing this package ###

Finally, run:
``` shell
pip install .
```
To install the package in editable mode, so that changes in this
directory propagate immediately, run:
``` shell
pip install -e .
```
To test the installation, from the project directory, run:
``` shell
python setup.py test
```
