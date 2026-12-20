export default async function run(page, ui) {
  await page.evaluate(() => localStorage.setItem('tttg_key', 'AIzaFAKEkey'))
  await page.reload()
  await page.waitForTimeout(300)
  const snap = await ui.snapshot()
  await ui.click(snap.match(/@(e\d+) button "Cell 1"/)?.[1])
  await page.waitForTimeout(5000) // wait for failed API call (fake key) to fall back
  const state = await page.evaluate(() => ({
    texts: [...document.querySelectorAll('.cell')].map(c => c.textContent),
    toast: document.getElementById('toast').textContent,
  }))
  await page.screenshot({ path: 'shot3.png' })
  return state
}
