---
layout: page
permalink: /publications/
title: publications
description: "* denotes equal contribution. See also my <a href=\"https://scholar.google.com/citations?user=1SJ4uSgAAAAJ&hl=en\">Google Scholar</a>."
nav: true
nav_order: 2
---

<!-- _pages/publications.md -->

<style>
  /* Award labels (Spotlight / Oral): static badges, not link-style buttons */
  .publications .links a.award.btn {
    background-color: #c62828;
    border: 1px solid #c62828;
    color: #fff !important;
    font-weight: 600;
    border-radius: 999px;
    pointer-events: none;
    cursor: default;
  }
</style>

<!-- Bibsearch Feature -->

{% include bib_search.liquid %}

<div class="publications">

{% bibliography %}

</div>
