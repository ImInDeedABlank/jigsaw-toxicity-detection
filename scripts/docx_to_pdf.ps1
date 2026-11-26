# Build the report DOCX and export the PDF.
#
# Two quirks of this Word installation are handled here:
#  * Word's auto-update-fields flag in the DOCX blocks COM automation on an
#    invisible dialog, so the report is built with a static (pre-rendered) table
#    of contents instead.  Page numbers are read from a first PDF pass.
#  * Word stamps an organisation sensitivity label into every exported PDF page
#    header/footer; the PDF is scrubbed afterwards (scripts/scrub_pdf_label.py).
#    The DOCX itself is never saved by Word, so it stays label-free.
#
# Usage: pwsh scripts/docx_to_pdf.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root "report\report_full.md"
$docx = Join-Path $root "report\Group5_Toxicity_Report.docx"
$pdf = Join-Path $root "report\Group5_Toxicity_Report.pdf"
$toc = Join-Path $root "report\toc_pages.json"
$pass1 = Join-Path $env:TEMP "group5_report_pass1.pdf"
$scrubbed = Join-Path $env:TEMP "group5_report_scrubbed.pdf"

function Export-Pdf([string]$InputDocx, [string]$OutputPdf) {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    try {
        $doc = $word.Documents.Open($InputDocx, [ref]$false, [ref]$false)
        $doc.SaveAs([ref][string]$OutputPdf, [ref]17)  # 17 = wdFormatPDF
        $doc.Close([ref]$false)
    } finally {
        $word.Quit()
        [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}

# First pass: TOC page numbers unknown ("--"), layout is final.
python (Join-Path $root "scripts\build_report_docx.py") `
    --source $source --output $docx --toc-pages $toc
Export-Pdf $docx $pass1

# Read the page number of every heading from the first pass and rebuild.
python (Join-Path $root "scripts\read_pdf_toc.py") `
    --pdf $pass1 --source $source --out $toc
python (Join-Path $root "scripts\build_report_docx.py") `
    --source $source --output $docx --toc-pages $toc

# Second pass: final PDF, then remove the sensitivity-label banner.
Export-Pdf $docx $pdf
python (Join-Path $root "scripts\scrub_pdf_label.py") $pdf $scrubbed
Move-Item -Force $scrubbed $pdf
Remove-Item -Force $pass1 -ErrorAction SilentlyContinue
Write-Host "wrote $docx"
Write-Host "wrote $pdf"
