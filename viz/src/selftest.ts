/** 座標変換の自己検査をブラウザなしで走らせる (npm run selftest)。失敗があれば終了コード 1。 */
import { selfTest } from './orientation.js';

const results = selfTest();
for (const t of results) console.log(`${t.ok ? 'OK  ' : 'NG  '}${t.name}: ${t.detail}`);
const failed = results.filter((t) => !t.ok).length;
console.log(failed === 0 ? `全 ${results.length} 項目 OK` : `${failed} 項目が失敗`);
process.exit(failed === 0 ? 0 : 1);
