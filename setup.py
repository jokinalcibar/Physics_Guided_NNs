from setuptools import setup, find_packages

setup(
    name='Physics_Guided_NNs',
    version='0.1.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        # Your project dependencies
    ],
)
