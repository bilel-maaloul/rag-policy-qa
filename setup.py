"""Setup script for the Policy QA RAG system."""
from setuptools import setup, find_packages

setup(
    name="policy-qa-rag",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "openai>=1.12.0",
        "numpy>=1.24.0",
        "python-dotenv>=1.0.0",
    ],
    python_requires=">=3.10",
    entry_points={
        "console_scripts":  [
            "policy-qa=main:main",
        ],
    },
)