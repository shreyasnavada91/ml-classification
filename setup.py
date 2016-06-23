#!/usr/bin/env python
from setuptools import setup, find_packages

setup(
    name='ml-classification',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.11.0',
        'scipy>=0.18.0',
        'scikit-learn>=0.16.0',
        'pandas>=0.18.0',
        'matplotlib>=1.5.0',
        'seaborn>=0.7.0',
    ],
)
