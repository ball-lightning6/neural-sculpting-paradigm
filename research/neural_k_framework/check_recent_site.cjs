// 只读浏览本地静态站点，截图与检查结果留在临时验收目录。
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const { chromium } = require('C:/Users/ps/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');

const root = __dirname;
const output = path.resolve(root, '../../tmp/site_qa_20261123');
const routes = ['research-updates-latest.html', 'experiments/index.html', ...[16, 31, 33, 36, 37, 39, 40].map(n => `experiments/e${n}.html`)];

(async () => {
  fs.mkdirSync(output, {recursive: true});
  const browser = await chromium.launch({headless: true, executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe'});
  const checks = [];
  const errors = [];
  const failures = [];
  try {
    const page = await browser.newPage();
    page.on('pageerror', e => errors.push(String(e)));
    for (const [layout, width, height] of [['desktop', 1440, 1000], ['mobile', 390, 844]]) {
      await page.setViewportSize({width, height});
      for (const language of ['zh', 'en']) {
        for (const route of routes) {
          const relative = language === 'zh' ? route : `en/${route}`;
          await page.goto(pathToFileURL(path.join(root, 'site', relative)).href, {waitUntil: 'domcontentloaded'});
          await page.waitForFunction(() => !document.querySelector('script[src*="mathjax"]') || window.MathJax?.startup?.promise, undefined, {timeout: 5000}).catch(() => {});
          await page.evaluate(async () => {
            await document.fonts.ready;
            if (window.MathJax?.startup?.promise) await window.MathJax.startup.promise;
            await Promise.all([...document.images].map(img => { img.loading = 'eager'; return img.decode().catch(() => {}); }));
          });
          const check = await page.evaluate(() => {
            const main = document.querySelector('.article');
            const rect = main.getBoundingClientRect();
            return {
              documentWidth: document.documentElement.scrollWidth,
              main: {left: rect.left, right: rect.right, width: rect.width},
              brokenImages: [...document.images].filter(i => !i.complete || !i.naturalWidth).map(i => i.src),
              imageCount: document.images.length,
              mathErrors: document.querySelectorAll('mjx-merror').length,
              missingTocTargets: [...document.querySelectorAll('.toc a[href^="#"]')].filter(a => !document.getElementById(decodeURIComponent(a.hash.slice(1)))).length,
            };
          });
          const record = {layout, language, route, ...check};
          checks.push(record);
          if (check.documentWidth > width + 1 || check.brokenImages.length || check.mathErrors || check.missingTocTargets) failures.push(record);
          const filename = `${layout}_${language}_${path.basename(route, '.html')}`;
          await page.screenshot({path: path.join(output, `${filename}.png`)});
          if (route === 'experiments/index.html') {
            const search = page.locator('[data-experiment-search]');
            await search.fill('E40');
            if (await page.locator('[data-experiment-card]:visible').count() !== 1) throw Error('E40 search failed');
            await search.fill('');
            if (await page.locator('[data-experiment-card]:visible').count() !== 40) throw Error('Expected 40 experiment cards');
          }
          if (route === 'experiments/e39.html' || route === 'experiments/e40.html') {
            const figure = page.locator('.article-body .result-figure').first();
            await figure.scrollIntoViewIfNeeded();
            await page.screenshot({path: path.join(output, `${filename}_figure.png`)});
          }
          if (layout === 'mobile' && route === 'research-updates-latest.html') {
            const toggle = page.locator('[data-nav-toggle]');
            await toggle.click();
            if (await toggle.getAttribute('aria-expanded') !== 'true') throw Error('Mobile navigation did not open');
            await page.keyboard.press('Escape');
            if (await toggle.getAttribute('aria-expanded') !== 'false') throw Error('Mobile navigation did not close');
          }
        }
      }
    }
  } finally {
    await browser.close();
  }
  const report = {passed: !failures.length && !errors.length, checks, failures, errors};
  fs.writeFileSync(path.join(output, 'browser_checks.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({passed: report.passed, checked: checks.length, failures, errors, output}, null, 2));
  if (!report.passed) process.exitCode = 1;
})().catch(error => { console.error(error); process.exitCode = 1; });
