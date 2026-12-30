"""Optional local Noto Sans SC fallback. Requires fonttools."""
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools import subset
import sys
root=Path(__file__).parent
text=(root/'app.js').read_text()+(root/'index.html').read_text()+'正面反向俯视侧面'
f=TTFont(sys.argv[1])
if 'Noto Sans SC' not in str(f['name'].getDebugName(1)):
    raise ValueError('Use Noto Sans SC, covered by FONT-LICENSE.txt')
s=subset.Subsetter()
s.populate(text=''.join(set(i for i in text if ord(i)>127)))
s.subset(f)
f.flavor='woff'
f.save(sys.argv[2])
