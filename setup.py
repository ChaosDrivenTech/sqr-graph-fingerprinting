from setuptools import setup, find_packages

setup(
    name="sqr-graph-fingerprinting",
    version="1.0.0",
    author="A.A. Stevens",
    author_email="chaos.driven.tech@proton.me",
    description="Graph structural fingerprinting via Transverse-Field Ising Model evolution",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/chaosdriventech/sqr-graph-fingerprinting",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=["numpy>=1.20"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    keywords="spectral-graph-fingerprinting quantum-hamiltonians eeg-classification graph-topology",
    project_urls={
        "Documentation": "https://github.com/chaosdriventech/sqr-graph-fingerprinting",
        "Source": "https://github.com/chaosdriventech/sqr-graph-fingerprinting",
        "Bug Tracker": "https://github.com/chaosdriventech/sqr-graph-fingerprinting/issues",
    },
)
