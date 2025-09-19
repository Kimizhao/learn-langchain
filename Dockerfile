FROM continuumio/miniconda3:latest

# 设置清华镜像源
RUN sed -i 's/deb.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list && \
    sed -i 's/security.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list

# 安装 libreoffice 及相关依赖
RUN apt-get update && \
    apt-get install -y libreoffice && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 设置conda使用清华源
RUN conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/ && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ && \
    conda config --set show_channel_urls yes

# 设置pip使用清华源
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 创建conda环境并激活
RUN conda create -n langchain python=3.11 -y
SHELL ["conda", "run", "-n", "langchain", "/bin/bash", "-c"]

# 安装 Python 依赖
COPY pyproject.toml ./
COPY . .
RUN pip install --upgrade pip && pip install -e .

# 设置默认使用conda环境
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "langchain"]
CMD ["python", "examples/ollama_file_chat.py"]