# Native delivery of the proposal deck: PowerPoint saves a copy with Roboto embedded, exports the PDF and previews.
# Run from WSL:  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w Project/Slides/deliver.ps1)"
# Roboto is registered for this session only (secquoia-deck's load_fonts.ps1); nothing is installed.
# Same steps as Fault_Tolerant_Quantum_Algorithms/docs/slides/deliver.ps1.
param([string]$SecquoiaDeck = (Join-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent) 'secquoia-deck'))
$ErrorActionPreference = 'Stop'
$fonts = Join-Path $SecquoiaDeck 'output\angle_setting\fonts\load_fonts.ps1'
$source = Join-Path $PSScriptRoot 'source\STAT546_Proposal_Deck.pptx'
$manifest = Join-Path $PSScriptRoot 'source\STAT546_Proposal_Deck.json'
$previews = Join-Path $PSScriptRoot 'previews'
& $fonts | Out-Null
try {
  & (Join-Path $SecquoiaDeck 'scripts\finalize_deck.ps1') -Deck $source -Manifest $manifest -OutputDirectory $PSScriptRoot -Previews
  New-Item -ItemType Directory -Force -Path $previews | Out-Null
  Get-ChildItem -Path $PSScriptRoot -Filter 'STAT546_Proposal_Deck-*.png' | Move-Item -Destination $previews -Force
} finally {
  & $fonts -Remove | Out-Null
}
