# Our project package.
import areabrief


# Simplest check: the package is installed and can be imported.
def test_package_imports():
    assert areabrief.__name__ == "areabrief"
