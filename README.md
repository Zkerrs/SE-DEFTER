# SE-DEFTER

Sistema Embarcado de Detecção de Fadiga em Tempo Real.

Trabalho de Conclusão de Curso do Bacharelado em Ciência da Computação da Universidade Tuiuti do Paraná, Curitiba, 2026.

**Autores:** Iuker de Souza Santos e Murilo Henrique Baruffi  
**Orientadora:** Profa. Alessandra Dickel Molina

**Título:** Detecção de Fadiga ao Volante em Tempo Real: uma Implementação de Visão Computacional Embarcada em Raspberry Pi 4.

O protótipo observa o rosto do condutor no próprio equipamento. Nada é enviado para a nuvem. A câmera da placa é uma IMX219 NoIR, já com os emissores infravermelhos, para a cena noturna sem luz visível no rosto.

Três sinais alimentam o alerta sonoro:

- **EAR** (*Eye Aspect Ratio*): olho fechado, quando a abertura fica abaixo de 72% do repouso da sessão por 1,0 s.
- **MAR** (*Mouth Aspect Ratio*): bocejo, quando a abertura se sustenta por 0,8 s.
- **Pose da cabeça**: inclinação para baixo em relação ao repouso da sessão, confirmada depois de 1,6 s.

O mesmo desenho roda em dois lugares. No notebook, a captura é a webcam integrada. Na Raspberry Pi 4, a captura é a IMX219, e o conjunto fica numa carcaça e num suporte impressos em 3D pelos autores.

## O que este repositório contém

Os caminhos partem da raiz.

| Pasta | O que é |
| --- | --- |
| `notebook/` | Monitor no computador, com a webcam integrada, dependências e modelos. |
| `raspberry_pi/` | Monitor na placa, com a câmera IMX219, o instalador e os modelos. |

Cada pasta se basta. O notebook roda no computador. A Raspberry roda só na placa.

As duas trazem os mesmos arquivos de modelo em `models/`: o preditor de 68 pontos (`shape_predictor_68_face_landmarks.dat`) e o classificador Haar (`haarcascade_frontalface_default.xml`).


## Notebook

Entre na pasta e instale as dependências. O `dlib` é compilado na instalação e pede CMake e um compilador C++.

```bash
cd notebook
pip install -r requirements.txt
python main.py
```

A webcam integrada é o índice 0. `python main.py --webcam 0` faz o mesmo.

O `requirements.txt` pede `opencv-python`, `dlib`, `imutils`, `numpy`, `scipy`, `matplotlib` e `imageio-ffmpeg`.

O programa grava a auditoria em `notebook/outputs/auditoria`: série em CSV, gráficos e clipes do entorno de cada alerta confirmado.

## Raspberry Pi 4

Copie a pasta `raspberry_pi` para a área de trabalho da placa, em `~/Desktop/raspberry_pi`. Os comandos abaixo são os de `comandos-raspberry.txt`. Cole um por vez:

```bash
cd ~/Desktop/raspberry_pi
chmod +x install_pi.sh
./install_pi.sh
source venv/bin/activate
python main.py
```

O `install_pi.sh` atualiza os pacotes, instala o ambiente Python, o OpenCV da distribuição, as bibliotecas com que o `dlib` é compilado na placa, o `espeak`, o `ffmpeg` e o GStreamer com `libcamera`. No final, o script confere a câmera e se EAR e MAR saem finitos.

O OpenCV da placa é o `python3-opencv` do sistema, porque essa build enxerga a IMX219 por GStreamer. O `requirements.txt` desta pasta não instala OpenCV pelo pip: um pacote obtido por essa via em geral não traz esse backend, e a câmera não abre. O ambiente virtual é criado com `python3 -m venv --system-site-packages` para o `cv2` do sistema aparecer dentro dele.

O programa grava a auditoria em `raspberry_pi/outputs/auditoria`, igual ao notebook, e ainda o log da sessão.

## O que cada arquivo faz

Nas duas pastas, o laço é o mesmo: quadro, cinza, rosto, 68 pontos, EAR, MAR, pose, regra temporal e auditoria.

| Arquivo | Função |
| --- | --- |
| `main.py` | Ponto de entrada. Lê a configuração e inicia o monitor. |
| `config.py` | Limiares, tempos e caminhos dos modelos. |
| `monitor.py` | Laço da sessão: detecção, métricas, alerta e registro. |
| `detectors.py` | Localização do rosto e dos 68 pontos. |
| `metrics.py` | EAR, MAR e pose da cabeça. |
| `alerts.py` | Alerta sonoro. |
| `audit.py` | CSV, gráficos, clipes e relatório. |
| `requirements.txt` | Pacotes Python daquela pasta. |
| `models/` | Preditor de 68 pontos e classificador Haar. |

Só na placa:

| Arquivo | Função |
| --- | --- |
| `camera.py` | Captura da IMX219 por `libcamera`, guardando o quadro mais recente. |
| `install_pi.sh` | Instala os pacotes da placa e testa a câmera no final. |
| `comandos-raspberry.txt` | Os cinco comandos para instalar e iniciar. |

No notebook o detector padrão é o HOG do `dlib`. Na placa o padrão passa a ser o Haar, porque sob infravermelho o HOG deixa de devolver o rosto quando o olho fecha. O preditor de 68 pontos continua o mesmo.


