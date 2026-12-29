document.addEventListener('DOMContentLoaded', function() {
  // ----- Accessibility tweaks -----

  // 0) Skip-to-main-content link (WCAG 2.4.1 Bypass Blocks). The RTD theme renders
  // the full multi-level toctree before the content, so keyboard users need a way past it.
  var mainRegion = document.querySelector('[role="main"]');
  if (mainRegion) {
    if (!mainRegion.id) mainRegion.id = 'main-content';
    var skip = document.createElement('a');
    skip.className = 'skip-link';
    skip.href = '#' + mainRegion.id;
    skip.textContent = 'Skip to main content';
    document.body.insertBefore(skip, document.body.firstChild);
  }

  // 0b) Mobile / zoomed menu button. The theme's control is a bare <i> icon: it cannot be
  // focused, has no role and no name. Replace it with a button that keeps the theme's
  // delegated click handler (data-toggle), and report whether the menu is open.
  var menuIcon = document.querySelector('.wy-nav-top [data-toggle="wy-nav-top"]');
  if (menuIcon) {
    var menuBtn = document.createElement('button');
    menuBtn.type = 'button';
    menuBtn.setAttribute('data-toggle', 'wy-nav-top');
    menuBtn.setAttribute('aria-label', 'Open navigation menu');
    menuBtn.setAttribute('aria-expanded', 'false');
    menuBtn.innerHTML = '<span class="fa fa-bars" aria-hidden="true"></span>';
    menuIcon.replaceWith(menuBtn);
    menuBtn.addEventListener('click', function() {
      setTimeout(function() {
        var side = document.querySelector('nav.wy-nav-side');
        var open = !!side && side.classList.contains('shift');
        menuBtn.setAttribute('aria-expanded', String(open));
        menuBtn.setAttribute('aria-label', open ? 'Close navigation menu' : 'Open navigation menu');
        if (open) { var first = side.querySelector('a'); if (first) first.focus(); }
      }, 0);
    });
  }

  // 1) Search input ARIA
  var searchInput = document.querySelector('.wy-side-nav-search input[type="text"], .bd-search input[type="search"]');
  if (searchInput) {
    searchInput.setAttribute('role', 'searchbox');
    searchInput.setAttribute('aria-label', 'Search');
  }

  // 2) Navigation ARIA labels
  var navElements = document.querySelectorAll('[role="navigation"]');
  Array.prototype.forEach.call(navElements, function(nav) {
    if (!nav.hasAttribute('aria-label')) {
      nav.setAttribute('aria-label', 'Main navigation');
    }
  });

  // 3) Headings missing aria-level
  var headings = document.querySelectorAll('[role="heading"]:not([aria-level])');
  Array.prototype.forEach.call(headings, function(heading) {
    heading.setAttribute('aria-level', '2');
  });

  // ----- Scrollable focusability (WCAG 2.1.1) -----

  // Code blocks, wide tables and inline-styled panels that overflow get a Tab stop and a
  // unique name, so they can be scrolled from the keyboard. Overflow is re-checked on load,
  // after a resize or zoom, and whenever a solution is opened: a block inside a closed
  // dropdown measures 0 px, and a block can start overflowing only after zooming.
  // (The sidebar is not tagged: it scrolls with the page and its links are focusable.)
  var scrollerCount = { 'Code example': 0, 'Table': 0, 'Scrollable content': 0 };
  function tagScrollers() {
    var groups = [
      ['Code example', document.querySelectorAll('div.highlight pre, pre')],
      ['Table', document.querySelectorAll('.wy-table-responsive')],
      ['Scrollable content', document.querySelectorAll('[style*="overflow"]')]
    ];
    groups.forEach(function(g) {
      Array.prototype.forEach.call(g[1], function(el) {
        if (el.hasAttribute('tabindex')) return;
        var cs = getComputedStyle(el);
        var canScroll = cs.overflowX !== 'visible' || cs.overflowY !== 'visible';
        var overflows = el.scrollWidth > el.clientWidth || el.scrollHeight > el.clientHeight;
        if (!canScroll || !overflows) return;
        scrollerCount[g[0]]++;
        el.setAttribute('tabindex', '0');
        if (!el.hasAttribute('role')) el.setAttribute('role', 'region');
        if (!el.hasAttribute('aria-label')) el.setAttribute('aria-label', g[0] + ' ' + scrollerCount[g[0]]);
      });
    });
  }
  tagScrollers();
  window.addEventListener('load', tagScrollers);
  var resizeTimer = null;
  window.addEventListener('resize', function() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(tagScrollers, 200);
  });
  document.addEventListener('toggle', tagScrollers, true);   // toggle does not bubble; capture it

  // ----- Iframe titles (generic, not course-specific) -----

  // Optional global mapping you can define elsewhere:
  // window.VIDEO_TITLE_MAP = { "<id>": "Your human-friendly title", ... }
  var videoTitleMap = (window.VIDEO_TITLE_MAP || {});
  var fallbackTitles = {
    youtube: 'Embedded YouTube video',
    vimeo: 'Embedded Vimeo video',
    generic: 'Embedded media'
  };

  function platformFromSrc(src) {
    if (!src) return 'generic';
    if (src.indexOf('youtube') !== -1 || src.indexOf('youtu.be') !== -1) return 'youtube';
    if (src.indexOf('vimeo') !== -1) return 'vimeo';
    return 'generic';
  }

  function parseYouTubeId(src) {
    if (!src) return null;
    var m;
    m = src.match(/embed\/([^?/#]+)/);
    if (m && m[1]) return m[1];
    m = src.match(/watch\?v=([^&?#]+)/);
    if (m && m[1]) return m[1];
    m = src.match(/youtu\.be\/([^?/#]+)/);
    if (m && m[1]) return m[1];
    return null;
  }

  function parseVimeoId(src) {
    if (!src) return null;
    var m = src.match(/vimeo\.com\/(?:video\/)?(\d+)/);
    return (m && m[1]) ? m[1] : null;
  }

  // Add titles to iframes lacking a title
  var iframes = document.querySelectorAll('iframe:not([title])');
  Array.prototype.forEach.call(iframes, function(iframe) {
    // 0) Allow explicit per-iframe override
    var dataTitle = iframe.getAttribute('data-title');
    if (dataTitle) {
      iframe.setAttribute('title', dataTitle);
      return;
    }

    var src = iframe.getAttribute('src') || '';
    var platform = platformFromSrc(src);

    if (platform === 'youtube') {
      var yid = parseYouTubeId(src);
      if (yid && videoTitleMap[yid]) {
        iframe.setAttribute('title', videoTitleMap[yid]);
      } else {
        iframe.setAttribute('title', fallbackTitles.youtube);
      }
      return;
    }

    if (platform === 'vimeo') {
      var vid = parseVimeoId(src);
      if (vid && videoTitleMap[vid]) {
        iframe.setAttribute('title', videoTitleMap[vid]);
      } else {
        iframe.setAttribute('title', fallbackTitles.vimeo);
      }
      return;
    }

    iframe.setAttribute('title', fallbackTitles.generic);
  });

  // ----- Exercise and Solution Controls (sphinx-design dropdowns) -----

  // Find all exercise admonitions
  var exercises = document.querySelectorAll('div.admonition.exercise');
  
  // Only add controls if there are 3+ exercises on the page
  if (exercises.length >= 3) {
    var firstExercise = exercises[0];
    
    // Create control buttons container
    var controlDiv = document.createElement('div');
    controlDiv.className = 'exercise-controls';
    controlDiv.setAttribute('role', 'group');
    controlDiv.setAttribute('aria-label', 'Solution visibility controls');
    
    var expandBtn = document.createElement('button');
    expandBtn.type = 'button';
    expandBtn.className = 'expand-all-solutions';
    expandBtn.textContent = 'Show All Solutions';
    
    var collapseBtn = document.createElement('button');
    collapseBtn.type = 'button';
    collapseBtn.className = 'collapse-all-solutions';
    collapseBtn.textContent = 'Hide All Solutions';
    
    controlDiv.appendChild(expandBtn);
    controlDiv.appendChild(document.createTextNode(' '));
    controlDiv.appendChild(collapseBtn);
    
    // Insert before first exercise
    firstExercise.parentNode.insertBefore(controlDiv, firstExercise);
    
    // Every solution dropdown on the page: nested in its exercise, or placed right after it.
    function solutionDropdowns() {
      return Array.prototype.filter.call(
        document.querySelectorAll('[role="main"] details.sd-dropdown'),
        function(d) {
          var sum = d.querySelector('summary');
          return d.closest('.exercise') || d.classList.contains('solution') ||
                 (d.previousElementSibling && d.previousElementSibling.matches('div.admonition.exercise')) ||
                 (sum && /^\s*Solution/.test(sum.textContent));
        });
    }

    var solutionStatus = document.createElement('span');
    solutionStatus.className = 'visually-hidden';
    solutionStatus.setAttribute('aria-live', 'polite');
    controlDiv.appendChild(solutionStatus);

    function setAllSolutions(open) {
      var all = solutionDropdowns();
      all.forEach(function(d) { d.open = open; });
      // sphinx-togglebutton boxes inside exercises, if any
      Array.prototype.forEach.call(document.querySelectorAll('div.admonition.exercise .toggle'), function(el) {
        el.classList.toggle('toggle-hidden', !open);
      });
      solutionStatus.textContent = all.length + (all.length === 1 ? ' solution ' : ' solutions ') + (open ? 'shown' : 'hidden');
    }
    expandBtn.addEventListener('click', function() { setAllSolutions(true); });
    collapseBtn.addEventListener('click', function() { setAllSolutions(false); });
  }

  // Add ARIA attributes to sphinx-design dropdown summaries for accessibility
  var sdDropdowns = document.querySelectorAll('details.sd-dropdown, details');
  Array.prototype.forEach.call(sdDropdowns, function(details) {
    var summary = details.querySelector('summary');
    if (summary) {
      // Set initial state
      summary.setAttribute('aria-expanded', details.open ? 'true' : 'false');

      // Update on toggle
      details.addEventListener('toggle', function() {
        summary.setAttribute('aria-expanded', details.open ? 'true' : 'false');
      });
    }
  });

  // ----- Exercises as headings; solutions named after their exercise (WCAG 1.3.1, 2.4.6) -----

  // Exercise titles look like headings but are paragraphs, so they are exposed as headings
  // one level below the section they sit in. Each "Solution" button is named
  // "Solution to Exercise N", which keeps the visible word first (2.5.3 Label in Name).
  Array.prototype.forEach.call(document.querySelectorAll('div.admonition.exercise'), function(ex) {
    var title = ex.querySelector(':scope > .admonition-title');
    if (!title) return;
    var sec = ex.closest('section');
    var h = sec && sec.querySelector('h1, h2, h3, h4, h5');
    title.setAttribute('role', 'heading');
    title.setAttribute('aria-level', String(h ? Math.min(6, +h.tagName.charAt(1) + 1) : 3));
    var name = title.textContent.split(':')[0].trim();
    var dropdowns = Array.prototype.slice.call(ex.querySelectorAll('details.sd-dropdown'));
    var next = ex.nextElementSibling;
    if (next && next.matches('details.sd-dropdown')) dropdowns.push(next);
    dropdowns.forEach(function(d) {
      var sum = d.querySelector('summary');
      if (sum && /^\s*Solution/.test(sum.textContent) && !sum.hasAttribute('aria-label')) {
        sum.setAttribute('aria-label', sum.textContent.trim().replace(/\s+/g, ' ') + ' to ' + name);
      }
    });
  });

  // Heading, figure, table and equation permalinks: the theme's icon is a private-use
  // character, which became the link's name. Name them from the title attribute.
  Array.prototype.forEach.call(document.querySelectorAll('a.headerlink'), function(a) {
    var label = a.getAttribute('title') || 'Permalink';
    var parent = a.parentElement;
    if (parent && parent.classList.contains('eqno')) {
      label += ' ' + parent.textContent.replace(a.textContent, '').trim();
    }
    a.setAttribute('aria-label', label);
  });

  // Search page: give it an h1 and announce "Search finished, found N pages".
  var searchResults = document.getElementById('search-results');
  if (searchResults) {
    searchResults.setAttribute('aria-live', 'polite');
    if (!document.querySelector('[role="main"] h1')) {
      var searchH1 = document.createElement('h1');
      searchH1.textContent = 'Search';
      searchResults.parentNode.insertBefore(searchH1, searchResults);
    }
  }

  // Copy buttons confirm with an icon and a colour only; say it as well.
  var copyStatus = document.createElement('div');
  copyStatus.className = 'visually-hidden';
  copyStatus.setAttribute('aria-live', 'polite');
  document.body.appendChild(copyStatus);
  document.addEventListener('click', function(e) {
    if (e.target.closest && e.target.closest('button.copybtn')) {
      copyStatus.textContent = '';
      setTimeout(function() { copyStatus.textContent = 'Copied to clipboard'; }, 50);
    }
  });

  // ----- Landmark regions (WCAG 1.3.1 / 2.4.1) -----

  // The RTD theme leaves the footer's "Built with Sphinx …" text as a direct child
  // of <footer>, outside any landmark (axe "region"). Promote the whole footer to a
  // single contentinfo landmark so all of its content is contained, and demote the
  // theme's inner contentinfo div to avoid duplicate landmarks.
  var footer = document.querySelector('.wy-nav-content footer');
  if (footer) {
    var innerCI = footer.querySelector('[role="contentinfo"]');
    if (innerCI) innerCI.removeAttribute('role');
    footer.setAttribute('role', 'contentinfo');
    // The prev/next buttons are pagination; the theme mislabels them "Footer".
    var pager = footer.querySelector('.rst-footer-buttons[role="navigation"]');
    if (pager) pager.setAttribute('aria-label', 'Pagination');
  }

  // Give every navigation landmark a UNIQUE accessible name (axe "landmark-unique").
  // The sidebar <nav> and any in-page "Contents" <nav> are both unlabelled by default.
  var sideNav = document.querySelector('nav.wy-nav-side');
  if (sideNav && !sideNav.hasAttribute('aria-label')) {
    sideNav.setAttribute('aria-label', 'Documentation sidebar');
  }
  Array.prototype.forEach.call(document.querySelectorAll('nav.contents.local'), function(toc) {
    if (!toc.hasAttribute('aria-label') && !toc.hasAttribute('aria-labelledby')) {
      var title = toc.querySelector('.topic-title');
      toc.setAttribute('aria-label', (title && title.textContent.trim()) || 'Page contents');
    }
  });

  // ----- Bibliography citation roles (WCAG 4.1.2) -----

  // docutils renders citation lists with role="list" whose children carry the
  // DEPRECATED and disallowed roles doc-biblioentry / doc-backlink, which trip axe
  // (aria-required-children, aria-allowed-role, aria-deprecated-role). Strip the
  // ARIA roles — the citations still read correctly as text/links to assistive tech.
  Array.prototype.forEach.call(
    document.querySelectorAll('.citation-list[role="list"], [role="doc-biblioentry"], [role="doc-backlink"]'),
    function(el) { el.removeAttribute('role'); }
  );

  // ----- Download notebook .ipynb links -----
  // The site's Jekyll build (the jekyll-jupyter-notebook plugin) turns every .ipynb into an
  // HTML page, so github.io has no notebook file to hand out: an address ending in .ipynb
  // answers with that page. The Download links therefore point at the notebook in the site
  // repository (raw.githubusercontent.com). That host is another origin and sends text/plain,
  // so the download attribute alone would show the file as text. Intercept the click, fetch
  // the file (CORS is open there: access-control-allow-origin: *) and save it under its own
  // name. A reply that is not a notebook is never saved as one.
  Array.prototype.forEach.call(document.querySelectorAll('a[href$=".ipynb"]'), function(a) {
    a.addEventListener('click', function(e) {
      // Respect modified clicks (open-in-new-tab, etc.) and already-handled events.
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      var url = a.href;
      var name = a.getAttribute('download') || url.split('/').pop().split('?')[0];
      fetch(url).then(function(r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.arrayBuffer();
      }).then(function(buf) {
        // A notebook is a JSON object, so its first character is "{". A web page starts with "<".
        var head = new Uint8Array(buf, 0, Math.min(buf.byteLength, 64));
        var i = (head[0] === 0xEF && head[1] === 0xBB && head[2] === 0xBF) ? 3 : 0;
        while (i < head.length && (head[i] === 0x20 || head[i] === 0x09 || head[i] === 0x0A || head[i] === 0x0D)) i++;
        if (head[i] !== 0x7B) throw new Error('not a notebook');
        var objUrl = URL.createObjectURL(new Blob([buf], { type: 'application/x-ipynb+json' }));
        var tmp = document.createElement('a');
        tmp.href = objUrl;
        tmp.download = name;
        document.body.appendChild(tmp);
        tmp.click();
        tmp.remove();
        setTimeout(function() { URL.revokeObjectURL(objUrl); }, 1500);
      }).catch(function() { window.open(url, '_blank'); }); // fallback: open in a new tab
    });
  });
});

// ----- Keyboard focus starts in the content, not the sidebar (WCAG 2.4.1, 2.4.3) -----
// On load and on every hashchange the theme scrolls the current sidebar entry into view,
// which in Chromium moves the place the next Tab starts from into the sidebar. The skip
// link and in-page links then led straight back to the sidebar. Put the starting point
// back: on the link's target, or at the top of the page.
(function() {
  function setFocusStart(el) {
    var had = el.hasAttribute('tabindex');
    if (!had) el.setAttribute('tabindex', '-1');
    el.focus({ preventScroll: true });
    if (!had) el.removeAttribute('tabindex');
  }
  function focusStartFromHash() {
    var id = decodeURIComponent(location.hash.slice(1));
    var target = id && document.getElementById(id);
    setFocusStart(target || document.body);
  }
  window.addEventListener('load', function() { setTimeout(focusStartFromHash, 0); });
  window.addEventListener('hashchange', function() { setTimeout(focusStartFromHash, 0); });
})();

// ----- Sidebar expand buttons and toggle boxes (they do not exist until load) -----
window.addEventListener('load', function() {
  // The theme puts an expand button inside every sidebar link that has children. It is
  // 15 px wide, named with a private-use icon character, and nested in a link. The link
  // itself opens the branch, so the button is taken out of the Tab order and hidden from
  // assistive technology; mouse users can still click it.
  Array.prototype.forEach.call(document.querySelectorAll('button.toctree-expand'), function(b) {
    b.setAttribute('tabindex', '-1');
    b.setAttribute('aria-hidden', 'true');
  });

  // sphinx-togglebutton names every button "Toggle hidden content". Name each one with
  // the visible word (Show / Hide) and the title of the box it opens.
  Array.prototype.forEach.call(document.querySelectorAll('button.toggle-button'), function(b) {
    var box = b.closest('.admonition') || b.parentElement;
    var titleEl = box && box.querySelector('.admonition-title');
    var title = titleEl ? titleEl.textContent.replace(/\s+/g, ' ').trim() : 'hidden content';
    function label() {
      var open = b.getAttribute('aria-expanded') === 'true';
      b.setAttribute('aria-label', (open ? 'Hide ' : 'Show ') + title);
    }
    label();
    b.addEventListener('click', function() { setTimeout(label, 0); });
  });
});

// ----- Printing and saving as PDF keep every solution (WCAG 1.3.1) -----
// A closed <details> prints nothing, so open them for the print and close them after.
window.addEventListener('beforeprint', function() {
  Array.prototype.forEach.call(document.querySelectorAll('details:not([open])'), function(d) {
    d.setAttribute('data-print-opened', '');
    d.open = true;
  });
});
window.addEventListener('afterprint', function() {
  Array.prototype.forEach.call(document.querySelectorAll('details[data-print-opened]'), function(d) {
    d.open = false;
    d.removeAttribute('data-print-opened');
  });
});
