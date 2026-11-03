// Build the working notebook from the instructor's AILAB_w7_v2 notebook:
// fill in the Generator / Discriminator TODO cells, replace the editable STEP 1 settings, STEP 7
// objective and STEP 8 training cells, and add (markdown + code) cells for the GPU training tensor,
// a layer-by-layer architecture check, the validation FID monitor and a validation-only analysis.
// Every other instructor code cell (incl. the FINAL FID EVALUATION cell) is checked to be byte-identical.
// Usage: node scripts/build_template.js [out.ipynb]
const fs = require('fs');
const path = require('path');

const root = path.join(__dirname, '..');
const src = path.join(root, 'AILAB_w7_v2.ipynb');
const out = process.argv[2] || path.join(root, 'AILAB_w7_template.ipynb');
const cellDir = path.join(__dirname, 'cells');

const nb = JSON.parse(fs.readFileSync(src, 'utf8'));
const orig = JSON.parse(fs.readFileSync(src, 'utf8'));
const text = c => (Array.isArray(c.source) ? c.source.join('') : c.source);
const toSource = s => s.replace(/\n+$/, '').split(/(?<=\n)/);
const read = f => fs.readFileSync(path.join(cellDir, f), 'utf8');
const code = s => ({ cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: toSource(s) });
const md = s => ({ cell_type: 'markdown', metadata: {}, source: toSource(s) });
const isCode = (c, s) => c.cell_type === 'code' && text(c).includes(s);
const find = s => {
  const i = nb.cells.findIndex(c => isCode(c, s));
  if (i < 0) throw new Error('cell not found: ' + s);
  return i;
};

const KEYS = {
  hp: '# STEP 1: IMPORT LIBRARIES AND CONFIGURE TRAINING',
  gen: '# 40 points — GENERATOR IMPLEMENTATION',
  disc: '# 40 points — DISCRIMINATOR IMPLEMENTATION',
  obj: '# STEP 7: DEFINE THE TRAINING OBJECTIVE AND OPTIMIZERS',
  train: '# STEP 8: TRAIN DCGAN',
};
const EDITABLE = /^(BATCH_SIZE|NUM_EPOCHS|LEARNING_RATE|BETA1|TRAIN_SEED) = /;

// Instructor lines that must survive in our version of a cell: everything except comments,
// TODO placeholders, `raise NotImplementedError` and (STEP 1) the editable setting values.
function keptLines(s) {
  return s.split('\n').filter(l => l.trim() && !/^\s*#/.test(l) && !/NotImplementedError/.test(l)
    && !EDITABLE.test(l));
}
function replaceCell(key, file, mustKeep = []) {
  const i = find(KEYS[key]);
  const after = read(file);
  for (const l of mustKeep) {
    if (!after.includes(l)) throw new Error(`${file}: instructor line missing: ${l}`);
  }
  nb.cells[i].source = toSource(after);
  return i;
}
const kept = key => keptLines(text(nb.cells[find(KEYS[key])]));

replaceCell('hp', 'hp.py', kept('hp').concat([
  '# FIXED ARCHITECTURE CONSTANTS — DO NOT CHANGE.', '# EDITABLE TRAINING SETTINGS — NO MAXIMUM EPOCH COUNT.']));
replaceCell('gen', 'generator.py', kept('gen'));
replaceCell('disc', 'discriminator.py', kept('disc'));
replaceCell('obj', 'objective.py', ['criterion', 'optimizer_G = torch.optim.Adam(', 'optimizer_D = torch.optim.Adam(',
  'train_loss_G = []', 'train_loss_D = []']);
replaceCell('train', 'train.py', ['assert len(train_loss_G) == NUM_EPOCHS and len(train_loss_D) == NUM_EPOCHS',
  'train_loss_D.append(avg_d)', 'train_loss_G.append(avg_g)',
  'generated_images.detach()', 'loss_d = criterion(real_scores, real_targets) + criterion(fake_scores, fake_targets)']);

// Added cells (markdown header + code) right after an instructor code cell.
function insertAfter(key, header, file) {
  const i = find(key);
  nb.cells.splice(i + 1, 0, md(read(header)), code(read(file)));
}
insertAfter('# STEP 3: LOAD CELEBA DATA', 'cache_header.md', 'cache.py');
insertAfter('# STEP 6: MODEL INITIALIZATION', 'check_header.md', 'check.py');
insertAfter(KEYS.obj, 'valfid_header.md', 'valfid.py');
{
  const q = find('# STEP 10: VISUALIZE 16 GENERATED FACES');
  if (!/^## 6\. Final Quantitative Evaluation/m.test(text(nb.cells[q + 1]))) throw new Error('expected FID section after STEP 10');
  insertAfter('# STEP 10: VISUALIZE 16 GENERATED FACES', 'analysis_header.md', 'analysis.py');
}
{
  const t = nb.cells.findIndex(c => c.cell_type === 'markdown' && text(c).includes('### Team Members'));
  if (t < 0) throw new Error('team cell not found');
  nb.cells[t].source = toSource(read('team.md'));
}

// Every other instructor code cell must be byte-identical, in the same order.
const replaced = c => Object.values(KEYS).some(k => text(c).includes(k));
const origRest = orig.cells.filter(c => c.cell_type === 'code' && !replaced(c)).map(text);
const ours = nb.cells.filter(c => c.cell_type === 'code').map(text);
let j = 0;
for (const s of ours) if (j < origRest.length && s === origRest[j]) j++;
if (j !== origRest.length) throw new Error('instructor cell changed or reordered: ' + origRest[j].split('\n')[0]);
const finalCell = c => isCode(c, 'FINAL FID EVALUATION — DO NOT MODIFY THIS CELL');
if (text(nb.cells.find(finalCell)) !== text(orig.cells.find(finalCell))) throw new Error('FINAL cell changed');
if (!text(nb.cells.find(c => isCode(c, KEYS.train))).includes('history')) throw new Error('train cell not replaced');

for (const c of nb.cells) if (c.cell_type === 'code') { c.outputs = []; c.execution_count = null; }
fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n');
console.log('wrote', out, nb.cells.length, 'cells');
