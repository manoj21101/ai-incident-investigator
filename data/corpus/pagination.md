# Pagination

List endpoints return results in pages. By default a page contains 25 objects. You can request up to 100 objects per page using the limit parameter.

Nimbus uses cursor-based pagination. To fetch the next page, pass the id of the last object you received in the starting_after parameter. The response includes a has_more flag that tells you whether another page exists.

Cursors stay valid while you iterate, even if new objects are created in the meantime, which makes this approach safer than page numbers for data that changes often.
