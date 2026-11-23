# Execução CUDA na máquina local

Hardware verificado em 23/11/2026: NVIDIA T400 4 GB, compute capability 7.5,
driver 474.14 (API CUDA 11.4), CPU com 20 núcleos físicos e 28 lógicos.
O ambiente CPU da execução anterior usa PyTorch 2.14.1+cpu e permanece preservado.

O ambiente CUDA separado fica fora da pasta sincronizada:
`C:/Users/jefferson.ffaria/.venvs/urban-flood-cu118`.
Usa Python 3.12 e a distribuição oficial PyTorch 2.6.0+cu118. A compatibilidade
do driver foi verificada com alocação CUDA, multiplicação de matrizes e
retropropagação reais. Nenhum driver ou configuração do Windows foi alterado.

Fontes do provedor:
- [PyTorch 2.6 / CUDA 11.8](https://docs.pytorch.org/get-started/previous-versions/)
- [Compatibilidade de versões menores CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

Esse ambiente é uma alternativa registrada ao lock CPU, não uma reprodução
idêntica dele. Fixar e registrar as dependências efetivamente instaladas.
Não rodar `uv sync` com o lock CPU dentro do ambiente CUDA, pois isso substituiria
o PyTorch escolhido. O ambiente existente e o `uv.lock` original não são alterados.

## Protocolo

O módulo de desenvolvimento aceita `--device cuda --retrain-reference`. Cada
variante e a referência são treinadas no mesmo dispositivo e ambiente. Os seis
threads de CPU continuam sendo usados para operações no host. CPU e GPU não
constituem duas execuções independentes nesse modo.

Trocar PyTorch ou dispositivo exige retreinar a referência: não comparar uma
ablação nova em CUDA com uma referência treinada em outro backend como se a
ablação fosse a única diferença. Manter as sementes CPU e CUDA em resultados
separados. A persistência não requer treinamento nem CUDA.

O plano registra runtime CUDA, nome e memória da GPU, dispositivo de execução,
versões efetivas e `CUBLAS_WORKSPACE_CONFIG`. A política existente usa algoritmos
determinísticos em modo de aviso; não garante identidade numérica entre backends.

## Execução

No checkout CUDA, com o interpretador do ambiente separado e pasta nova:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
python -m urban_flood_stgnn.development --data data/processed/ufb_all --reference results/runs/local_extended_cpu_20261118_5seeds --output results/runs/validation_study_cuda_NOVA --seeds 7 19 43 --device cuda --retrain-reference
```

Antes do conjunto completo, executar testes reais de forward/backward do ST-GNN
e uma medição no grafo de validação com o batch planejado. Falhar explicitamente
se CUDA estiver indisponível, sem fallback silencioso. A GPU tem 4 GB; medir a
VRAM antes de aumentar batch ou modelo. O estudo CUDA mantém treino/validação
sem abrir arrays de teste, como o estudo CPU.
