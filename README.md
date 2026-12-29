# TradutorNativo

Aplicativo desktop em Python/PySide6 e linha de comando (CLI) para tradução de livros (**EPUB**, **PDF**, **MOBI** e **AZW3**), preservando formatação, estilos, imagens e sumário.

## Principais recursos

- **Múltiplos motores de tradução:**
  - **Google Tradutor** (4x paralelo, gratuito, com suporte a glossário).
  - **IA em Nuvem (`/v1` compatível com OpenAI):** Gemini, Groq, OpenRouter ou qualquer endpoint compatível.
  - **IA Local (100% offline):** Ollama, LM Studio e `llama.cpp` (`llama-server`).
  - **Modo Híbrido:** rascunho rápido via Google Tradutor com revisão contextual por IA.
- **Glossário por livro:** geração automática e edição manual para manter consistência de nomes, títulos e terminologia.
- **Pós-processamento editorial PT-BR:** normalização de travessões de diálogo, reticências e espaçamento.
- **Cache SQLite incremental:** reaproveita segmentos já traduzidos ao retomar ou reprocessar livros.
- **Recursos extras:** seleção de intervalo de capítulos, modo bilíngue, remoção opcional de watermarks de webnovels e revisão automática de qualidade (Auto-QA).

## Requisitos

- Python **3.10+**
- Dependências listadas em `requirements.txt`

## Instalação e uso

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Interface gráfica (Desktop)
```powershell
python native_app.py
```
No Windows, você também pode abrir diretamente por `Abrir_Tradutor_Nativo.bat`.

### Linha de comando (CLI)
```powershell
python cli.py --help
```

## Testes

```powershell
python -m unittest test_pipeline.py
```

## Empacotamento Windows (.exe)

```powershell
.\build_exe.bat
```
