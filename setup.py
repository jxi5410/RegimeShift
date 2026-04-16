from setuptools import setup, find_packages

setup(
    name="regime-shift",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[],
    extras_require={"dev": ["pytest>=7.0"]},
    description="RegimeShift: A long-horizon causal RL environment for frontier model benchmarking",
    author="jxi5410",
)
