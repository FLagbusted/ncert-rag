# Architecture figures for papers

Use the editable NCERT RAG SVG as the source for the architecture figure. Export a vector PDF for a LaTeX manuscript, or insert the SVG if the manuscript editor and publisher accept it. Follow the target venue's instructions for figure width, lettering, captions and accepted formats. [Architecture SVG](img/ncert-rag-architecture.svg) · [175 mm vector PDF](img/ncert-rag-architecture.pdf) · [Example proceedings artwork guidance](https://isigcse.acm.org/compute/2025/wp-content/uploads/2025/07/Instructionsforproceedingsauthorspdf.pdf#page=3)

## Draw or update the SVG

1. **Trace the implementation.** List the stages, inputs and stored outputs before drawing. For NCERT RAG, panel A shows corpus preparation and prepared restore. Panel B shows query-time retrieval, answer generation and the teacher's outputs. The dashed route loads the prepared release after verification. Solid arrows show build, query or file flow. [Index pipeline](../src/ncert_rag/pipeline.py) · [Prepared restore](../src/ncert_rag/prepared.py) · [Query pipeline](../src/ncert_rag/query.py) · [Settings](../config/settings.yaml)
2. **Lay out the paths.** In Inkscape, create the document at the intended aspect ratio. Add a rectangle and editable text for each stage, align related boxes, and connect them with orthogonal arrows. Use labels, arrow direction and line style so the flow is also readable in grayscale. [Inkscape tutorials](https://inkscape.org/learn/)
3. **Save an editable master.** Keep a `viewBox` for proportional scaling and group components with stable IDs. Keep labels as text in the master and add a `<title>` and `<desc>` for the figure. Use self-contained shapes, paths and text so the file opens without linked graphics. Save the source in `docs/img/` and use Git history to track it alongside the code. [SVG document structure](https://www.w3.org/TR/SVG2/struct.html#DescriptionAndTitleElements) · [SVG viewBox](https://www.w3.org/TR/SVG2/coords.html#ViewBoxAttribute)
4. **Check the final size.** This figure is laid out for a full-width **175 mm** example, where its smallest labels are about **7.9 pt**. If the template gives you less space, shorten labels, redraw the figure, or stack panels A and B vertically with larger lettering. Check both the color and grayscale render at the actual placed size. Make sure text fits, arrowheads are visible and the two preparation routes still read clearly.

## Export and place the figure

Export from the repository root with `rsvg-convert`. Install DejaVu Sans for the same text metrics as the checked example. Set `--width` to the width the paper will actually use. [librsvg export options](https://manpages.debian.org/trixie/librsvg2-bin/rsvg-convert.1.en.html)

```sh
xmllint --noout docs/img/ncert-rag-architecture.svg
rsvg-convert --format=pdf --width=175mm --keep-aspect-ratio \
  --output=ncert-rag-architecture.pdf docs/img/ncert-rag-architecture.svg
pdfinfo ncert-rag-architecture.pdf
pdffonts ncert-rag-architecture.pdf
pdfimages -list ncert-rag-architecture.pdf
```

Confirm the PDF has one page, its fonts are embedded, and `pdfimages` lists no image objects. Open the compiled manuscript and check the figure at its placed size. Keep the paper caption and alt text with the manuscript so the publisher can use them in its output.

In a two-column LaTeX template, `figure*` spans the full text width. Load `graphicx` in the preamble and keep the exported PDF with the manuscript sources. [LaTeX graphicx documentation](https://ctan.org/pkg/graphicx)

```latex
% Load \usepackage{graphicx} in the preamble.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{ncert-rag-architecture.pdf}
  \caption{NCERT RAG architecture for a school server. (A) The tenant index is
    built from NCERT chapter PDFs or restored from a pinned Hugging Face release
    after checksum verification. (B) The server combines BGE-M3 and BM25 rankings
    using reciprocal rank fusion (RRF), passes the top six passages to the local
    model, and returns answers with citations to textbook pages. Teachers can
    open pages and figures or export a worksheet with an answer key.}
  \label{fig:ncert-rag-architecture}
\end{figure*}
```

### Alt text

Two panels show NCERT chapter PDFs or a prepared release supplying a tenant index, followed by local hybrid retrieval and a cited answer with access to textbook pages, figures and worksheets.
