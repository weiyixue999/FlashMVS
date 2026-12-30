// npm install gltf-validator, then node tests/check_glb.cjs /path/to/files/*.glb
const fs = require("fs");
const path = require("path");
const gltf = require("gltf-validator");
async function run() {
  if (process.argv.length < 3) throw new Error('Pass at least one GLB path');
  const checks = [];
  for (const file of process.argv.slice(2)) {
    const name = path.basename(file);
    const result = await gltf.validateBytes(new Uint8Array(fs.readFileSync(file)), {uri: name, maxIssues: 100});
    const {numErrors, numWarnings, numInfos, messages} = result.issues;
    const report = {file: name, validator: result.validatorVersion, numErrors, numWarnings, numInfos,
      issues: messages, triangles: result.info.totalTriangleCount, vertices: result.info.totalVertexCount};
    if (numErrors || numWarnings) process.exitCode = 1;
    checks.push(report);
  }
  console.log(JSON.stringify(checks, null, 2));
}
run().catch(err => { console.error(err); process.exitCode = 1 });
