# Data structure

[OpenRec Algorithms](../README.md)

The [table definitions](../algorithm/meta) describe the columns available to local
algorithms. The [sample CSV files](https://github.com/open-rec/openrec/tree/master/data/test)
use a subset of optional fields. Use Unix seconds for the timestamps in these files.
Quote CSV fields containing commas and escape double quotes inside JSON values.

## Item

See [ItemTable](../algorithm/meta/item_table.py) for column order.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | Item identifier |
| `title` | string | yes | Display title and input for text retrieval |
| `category` | string | yes | Primary category |
| `subcategory` | string | no | Content subcategories |
| `tags` | string | no | Comma-separated tags |
| `scene` | string | yes | Recommendation scene, such as `scene_0` |
| `pub_time` | int | yes | Publication time |
| `modify_time` | int | no | Last update |
| `expire_time` | int | no | Expiration time |
| `status` | bool | yes | Serving eligibility flag |
| `weight` | int | no | Item weight |
| `ext_fields` | JSON | no | Additional item attributes |

## User

See [UserTable](../algorithm/meta/user_table.py) for column order.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | User identifier |
| `device_id` | string | yes | Device identifier |
| `name` | string | no | Display name |
| `gender` | bool | no | Encoded gender field |
| `age` | int | no | Age |
| `country` | string | no | Country or region |
| `city` | string | no | City |
| `phone` | int | no | Numeric field in the schema. Synthetic fixtures use placeholder strings. |
| `tags` | string | no | Comma-separated tags |
| `register_time` | int | no | Registration time |
| `login_time` | int | no | Login time |
| `ext_fields` | JSON | no | Additional user attributes |

## Event

See [EventTable](../algorithm/meta/event_table.py) for column order.
The event ID identifies an action. Several actions can share a recommendation trace.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | Event identifier |
| `user_id` | string | yes | Source user |
| `item_id` | string | yes | Target item |
| `trace_id` | string | yes | Recommendation trace |
| `session_id` | string | no | Session identifier |
| `request_id` | string | no | Request identifier |
| `role` | string | no | Participant role |
| `position` | int | no | Position within the list or session |
| `content` | string | no | Event content |
| `scene` | string | yes | Recommendation scene |
| `type` | string | yes | Action such as `expose`, `click`, `stay`, `collect` or `buy` |
| `value` | string | yes | Action-specific value |
| `time` | int | yes | Event time |
| `is_login` | bool | no | Whether the user was signed in |
| `ext_fields` | JSON | no | Additional event attributes |
