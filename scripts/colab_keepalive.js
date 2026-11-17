// Colab keep-alive — paste into the browser DevTools console (F12) on the Colab tab.
//
// Why this and not a print loop:
// Colab decides "idle" from the notebook page, not from whether the kernel is busy.
// A `while True: print(...)` cell keeps the GPU warm but does nothing for idle detection
// (we watched a session die with the GPU pinned at 100%). Touching the page does.
//
// Caveat: if Colab already recycled the VM, this reconnects you to a NEW runtime with
// none of your files or processes. It prevents the 90-minute idle disconnect, it does
// not resurrect a dead session.

(function keepAlive() {
  const everyMinutes = 5;
  const click = () => {
    const btn = document.querySelector('colab-connect-button');
    if (btn) {
      btn.click();
      console.log('[keep-alive] ping at', new Date().toLocaleTimeString());
    } else {
      console.warn('[keep-alive] connect button not found (page changed?)');
    }
  };
  click();
  setInterval(click, everyMinutes * 60 * 1000);
})();

// To stop it: reload the page, or run  clearInterval(...)  if you kept the id.
