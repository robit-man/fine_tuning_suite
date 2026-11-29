FROM python:3.13-slim@sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90
RUN pip install --no-cache-dir --no-deps evalplus==0.3.1 && \
    pip install --no-cache-dir numpy psutil appdirs wget tqdm tempdir multipledispatch tree-sitter==0.23.2 tree-sitter-python==0.23.6 datasets==4.4.1 termcolor
