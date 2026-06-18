func (d *postgresModel) Count(ctx context.Context, v interface{}, opts ...model.QueryOption) (int64, error) {
	schema, err := d.schema(v)
	if err != nil {
		return 0, err
	}
	q := model.ApplyQueryOptions(opts...)

	query := fmt.Sprintf("SELECT COUNT(*) FROM %s", quoteIdent(schema.Table))
	var args []any
	paramN := 1

	if len(q.Filters) > 0 {
		where, fArgs, _ := buildWhere(q.Filters, paramN)
		query += " WHERE " + where
		args = append(args, fArgs...)
	}

	var count int64
	err = d.db.QueryRowContext(ctx, query, args...).Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("model/postgres: count: %w", err)
	}
	return count, nil
}