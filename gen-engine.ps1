param([Parameter(ValueFromRemainingArguments=$true)]$ArgsList)
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
python "$scriptDir\cli.py" @ArgsList
