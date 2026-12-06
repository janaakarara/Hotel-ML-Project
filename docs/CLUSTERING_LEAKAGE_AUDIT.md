# Leakage audit: clustering (Task C)  [DRAFT, edit into your own words]

## Analysis point
Segments are discovered from what is known when the booking is made (before arrival). Nothing that is decided, paid or observed later is allowed in.

## Risks found and what was done
| Risk | Column(s) | Decision |
|---|---|---|
| Direct outcome | IsCanceled, ReservationStatus | dropped (a copy of the classification target) |
| Outcome timing | ReservationStatusDate | dropped (minus arrival date it predicts cancellation exactly) |
| Future event (paper) | AssignedRoomType, BookingChanges, DepositType | dropped: set near check-in or computed from payments before arrival/cancellation |
| Suspected future | RequiredCarParkingSpaces, TotalOfSpecialRequests | dropped: timing undocumented; parking had 0 cancellations in 1,886 bookings |
| Outcome-like | ADR | dropped from clustering; the regression target and defined from lodging transactions |
| Data errors | 219 rows with Adults = 0 | removed for clustering only |

Note: the parking decision was made by looking at the cancellation rate, so a label informed a feature choice. It only ever removes a feature (the conservative direction); it was never used to choose a hyperparameter or to score clusters.

## Why each kept feature is valid at booking time
LeadTime, StaysInWeekNights, StaysInWeekendNights, Adults, Children (as HasChildren): stated when booking. Meal, MarketSegment, CustomerType, Country: booking attributes. ReservedRoomType: the room originally reserved (not the later AssignedRoomType). ArrivalDateMonth (as sin/cos): known arrival date.

## Separation of steps
- Preprocessing (Yeo-Johnson/sqrt, z-score, frequency encoding, category grouping) is unsupervised and fitted on all 52,817 rows. Clustering has no target, so no train/test split is needed and no label enters.
- Dimensionality reduction: PCA is used only to draw 2-D plots; every model is fitted and scored in the 12-D space.
- Tuning: criteria are silhouette, BIC and stability only. IsCanceled and ADR are never used.
- Evaluation: ADR and IsCanceled are used only afterwards, to describe clusters (cluster_profiles.csv).
- Column-copy guard: every tuned model is checked (ARI/NMI) so a cluster is not just one input column.
