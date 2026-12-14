# Services API

<span class="search-boost">services bootstrap scheduler periodic job locking graceful shutdown</span>

::: services.bootstrap

    handler: python
    options:
      members_order: source

::: services.run_guard

    handler: python
    options:
      members_order: source

::: services.scheduler

    handler: python
    options:
      members_order: source
