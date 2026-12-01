# ncert-rag

Offline NCERT textbook Q&A for teachers. The prepared index covers **154 books across Classes 9–12** in English, Hindi and Sanskrit. Answers cite the book, chapter and printed page. Teachers can open the source page, see the textbook’s diagrams and export a worksheet with an answer key.

One school computer runs the app and the default Ollama model. After setup, teachers can use it in a browser on the school network without accounts or internet access. If the indexed books don’t cover a question, the app says so.

## Quick start

On Linux, macOS or Jetson, open a terminal in the repository and run the prepared setup. The first run creates a school declaration. Complete it, sign in to Hugging Face with access to the prepared dataset, and rerun setup until it prints `Done`. [Setup guide for GitHub access, Windows, the prepared index and school PDFs](docs/SETUP.md)

```sh
./setup.sh school --prepared && ./rag serve --tenant school
```

Open [the teacher page at localhost:8000](http://localhost:8000/). Try Class 10 Science and ask **How do guard cells open and close stomata?** Use **See page** to check the citation.

## Demo

[<img src="docs/demo/stomata-english.png" width="360" alt="Class 10 Science answer on guard cells with the cited NCERT textbook diagram">](docs/demo/README.md)

[All six recordings and screenshots](docs/demo/README.md) · [Maths worked example](docs/demo/maths-arithmetic-progression.mp4) · [Hindi Q&A](docs/demo/stomata-hindi.mp4) · [Sanskrit Q&A](docs/demo/sanskrit-shuchiparyavaranam.mp4)

## Docs

- [Run it on the school network, print worksheets and manage reports](docs/OPERATIONS.md)
- [How retrieval, citations and the textbook index work](docs/ARCHITECTURE.md)
- [What the server stores](reports/data-protection-record.md)
